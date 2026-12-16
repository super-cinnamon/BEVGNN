"""
stage3_train.py

Stage 3 (spec §16): train the history encoder, GNN, heads and loss weights on cached
graphs. Perception is not run. All ablations are config switches (configs/training/stage3.yaml):
edge rule and format (which cache is read), no-edge / categorical-edge baselines, with or
without query vectors, and the data fraction for learning curves.

With wandb on, each epoch also logs per-task losses, the learned loss weights,
precision-recall curves and drawings of fixed validation graphs (evaluation/risk_viz.py);
the per-scene graph recall of the cache is logged once at the start.

Inputs : Stage3Config, PathsConfig, model configs
Outputs: <paths.runs_root>/<run_name>/{best.pt, last.pt, history.json, run_config.yaml}
Used by: scripts/train_risk.py
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.experiment_log import MetricSink, WandbConfig, start_wandb
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.seeding import seed_everything
from ptw_risk.evaluation.predict import predict_risk
from ptw_risk.evaluation.risk import average_precision
from ptw_risk.model.baselines import no_edge_config
from ptw_risk.model.config_schema import GnnConfig, HeadsConfig
from ptw_risk.model.losses import RiskLoss
from ptw_risk.model.risk_model import build_risk_model
from ptw_risk.training.config_schema import Stage3Config
from ptw_risk.training.graph_dataset import (graph_cache_dir, load_scene_graphs, make_loader, select_fraction,
                                             split_scenes, zero_query_vectors)
from ptw_risk.training.loop import FitResult, LoopParts, fit

log = get_logger(__name__)


class RiskTrainingModule(nn.Module):
    """Risk model plus its loss module, so the learned loss weights are optimised and saved too."""

    def __init__(self, risk: nn.Module, loss: RiskLoss) -> None:
        super().__init__()
        self.risk, self.loss = risk, loss

    def forward(self, batch) -> dict:
        """Model outputs for a batch."""
        return self.risk(batch)


def resolve_device(name: str) -> torch.device:
    """'auto' -> cuda if available, else cpu."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ablation_gnn_config(gnn_cfg: GnnConfig, baseline: str) -> GnnConfig:
    """Apply the baseline switch to the GNN config."""
    if baseline == "no_edge":
        return no_edge_config(gnn_cfg)
    if baseline == "categorical_edge":
        categorical = dataclasses.replace(gnn_cfg.categorical_edges, enabled=True)
        return dataclasses.replace(gnn_cfg, categorical_edges=categorical)
    return gnn_cfg


def make_train_step(device: torch.device):
    """train_step(module, batch) -> loss dict, for training/loop.py."""
    def train_step(module: RiskTrainingModule, batch) -> dict:
        batch = batch.to(device)
        return module.loss(module(batch), batch)
    return train_step


def make_evaluator(device: torch.device, near_ego_radii_m: tuple[float, ...] = (10.0, 20.0)):
    """
    evaluate(module, loader) -> {val_pair_ap, val_scene_ap, val_<slice>_pair_ap...}, for training/loop.py.
    The slices are the ego-centred ones of evaluation/ego_risk.py (ego, near_<R>m, ego_near_<R>m),
    in-graph view with graph positions. The last prediction tables stay in `evaluate.last`
    (read by the epoch visuals).
    """
    from ptw_risk.evaluation.ego_risk import in_graph_slice_metrics

    def evaluate(module: RiskTrainingModule, loader: Iterable) -> dict[str, float]:
        tables = predict_risk(module.risk, loader, device)
        evaluate.last = tables
        pair_ap = average_precision(tables.pairs.score.to_numpy(), tables.pairs.label.to_numpy())
        scene_ap = average_precision(tables.scenes.score.to_numpy(), tables.scenes.label.to_numpy())
        slices = in_graph_slice_metrics(tables.pairs, list(near_ego_radii_m)) if len(tables.pairs) else {}
        return {"val_pair_ap": pair_ap, "val_scene_ap": scene_ap, **{f"val_{k}": v for k, v in slices.items()}}
    evaluate.last = None
    return evaluate


def make_epoch_visuals(evaluate: Any, graphs: list, device: torch.device, num_graphs: int = 4,
                       ego_ring_radius_m: float | None = None):
    """
    epoch_extras(module, epoch) for training/loop.py (wandb only): learned loss weights,
    validation precision-recall curves, and fixed validation graphs drawn with their
    predicted edge risk. With ego_ring_radius_m (pair_scope "ego_ring"), the graphs grey out
    the pairs outside the learned scope and the PR curves add the ego-ring slice.
    """
    import wandb
    from torch_geometric.data import Batch

    from ptw_risk.evaluation.ego_risk import slice_masks
    from ptw_risk.evaluation.risk_viz import figure_rgb, graph_figure, loss_weight_metrics, pick_graphs, pr_figure
    from ptw_risk.model.losses import ego_ring_mask

    chosen = pick_graphs(graphs, num_graphs)

    def extras(module: RiskTrainingModule, epoch: int) -> dict[str, Any]:
        out: dict[str, Any] = loss_weight_metrics(module.loss)
        tables = evaluate.last
        if tables is not None:
            pairs, scenes = tables.pairs, tables.scenes
            curves = {
                "pairs": (pairs.score.to_numpy(), pairs.label.to_numpy(),
                          average_precision(pairs.score.to_numpy(), pairs.label.to_numpy())),
                "scenes": (scenes.score.to_numpy(), scenes.label.to_numpy(),
                           average_precision(scenes.score.to_numpy(), scenes.label.to_numpy())),
            }
            if ego_ring_radius_m is not None and len(pairs):
                ring = pairs[slice_masks(pairs, [ego_ring_radius_m])[f"ego_ring_{ego_ring_radius_m:g}m"]]
                curves[f"ego ring {ego_ring_radius_m:g} m"] = (
                    ring.score.to_numpy(), ring.label.to_numpy(),
                    average_precision(ring.score.to_numpy(), ring.label.to_numpy()))
            out["val_viz/pr_curves"] = wandb.Image(figure_rgb(pr_figure(curves, f"validation, epoch {epoch}")))
        module.eval()
        for slot, index in enumerate(chosen):
            graph = graphs[index]
            outputs = module.risk(Batch.from_data_list([graph]).to(device))
            pair_scores = torch.sigmoid(outputs["pair_logits"]).float().cpu().numpy()
            scene_score = float(torch.sigmoid(outputs["scene_logit"]).view(-1)[0])
            scope = None if ego_ring_radius_m is None else ego_ring_mask(graph, ego_ring_radius_m).cpu().numpy()
            fig = graph_figure(graph, pair_scores, scene_score, f"epoch {epoch} | val graph {slot}", scope=scope)
            out[f"val_viz/graph_{slot}"] = wandb.Image(figure_rgb(fig))
        return out

    return extras


def log_graph_recall(sink: MetricSink, graphs_by_split: dict[str, list], scenes_by_split: dict[str, list]) -> None:
    """Per-scene graph recall of risky pairs (the Stage 2 cache), as a wandb table at step 0."""
    import wandb

    from ptw_risk.common.tokens import scene_token
    from ptw_risk.evaluation.risk_viz import recall_rows

    names = {scene_token(n): n for scenes in scenes_by_split.values() for n in scenes}
    rows = recall_rows(graphs_by_split, names)
    table = wandb.Table(columns=["split", "scene", "risky_pairs", "in_graph", "recall", "frames"], data=rows)
    summary = {}
    for split in graphs_by_split:
        gt = sum(r[2] for r in rows if r[0] == split)
        covered = sum(r[3] for r in rows if r[0] == split)
        summary[f"graph_recall/{split}"] = covered / gt if gt else float("nan")
    sink.log({"graph_recall/per_scene": table, **summary}, step=0)


def load_split_graphs(cfg: Stage3Config, paths: PathsConfig, split: str, fraction: float) -> list:
    """Graphs of one split, subsampled by scene and with the query ablation applied."""
    scenes = split_scenes(Path(paths.data_root) / cfg.splits_file, split)
    scenes = select_fraction(scenes, fraction, cfg.seed)
    cache = graph_cache_dir(paths.graph_root, cfg.format, cfg.model_ver, cfg.edge_rule)
    graphs = load_scene_graphs(cache, scenes)
    if not cfg.ablation.with_query_vectors:
        graphs = zero_query_vectors(graphs, cfg.ablation.query_slice)
    return graphs


def train_on_graphs(train_graphs: list, val_graphs: list, configs: tuple[Stage3Config, GnnConfig, HeadsConfig],
                    out_dir: Path, sink: MetricSink | None = None, visuals: bool = False) -> FitResult:
    """
    Build the model for the configured ablation and fit it.

    Args:
        train_graphs, val_graphs: lists of PyG Data (spec §13.4).
        configs: (stage 3, GNN, heads) configs.
        out_dir: run directory.
        sink:    optional metric sink (wandb), see common/experiment_log.py.
        visuals: also log per-epoch figures (needs a wandb sink).
    """
    cfg, gnn_cfg, heads_cfg = configs
    if not train_graphs:
        raise ValueError("no training graphs")
    device = resolve_device(cfg.device)
    risk = build_risk_model(ablation_gnn_config(gnn_cfg, cfg.ablation.baseline), heads_cfg, train_graphs[0])
    ring = cfg.pair_scope_radius_m if cfg.pair_scope == "ego_ring" else None
    module = RiskTrainingModule(risk, RiskLoss(heads_cfg.loss, ring)).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    radii = (10.0, 20.0) if cfg.pair_scope_radius_m in (10.0, 20.0) else (10.0, 20.0, cfg.pair_scope_radius_m)
    evaluate = make_evaluator(device, radii)
    extras = make_epoch_visuals(evaluate, val_graphs, device, ego_ring_radius_m=ring) \
        if visuals and sink is not None else None
    parts = LoopParts(optimizer,
                      make_loader(train_graphs, cfg.batch_size, True, cfg.num_workers),
                      make_loader(val_graphs, cfg.batch_size, False, cfg.num_workers),
                      make_train_step(device), evaluate, sink, extras)
    return fit(module, parts, cfg.loop, out_dir)


def run_stage3(cfg: Stage3Config, paths: PathsConfig, gnn_cfg: GnnConfig, heads_cfg: HeadsConfig,
               wandb_cfg: WandbConfig | None = None) -> FitResult:
    """
    Full Stage 3 run: seed, load graphs, train, write the resolved config; tracked in wandb
    when `wandb_cfg` is given and enabled.

    Returns:
        FitResult (best epoch and validation metric).
    """
    seed_everything(cfg.seed)
    out_dir = Path(paths.runs_root) / cfg.run_name
    configs = {"stage3": cfg, "gnn": gnn_cfg, "heads": heads_cfg, "paths": paths}
    write_run_config(configs, out_dir)
    train_graphs = load_split_graphs(cfg, paths, cfg.train_split, cfg.data_fraction)
    val_graphs = load_split_graphs(cfg, paths, cfg.val_split, 1.0)
    sink = start_wandb(wandb_cfg, cfg.run_name, configs, out_dir) if wandb_cfg else None
    try:
        if sink is not None:
            scenes = {s: split_scenes(Path(paths.data_root) / cfg.splits_file, s)
                      for s in (cfg.train_split, cfg.val_split)}
            log_graph_recall(sink, {cfg.train_split: train_graphs, cfg.val_split: val_graphs}, scenes)
        result = train_on_graphs(train_graphs, val_graphs, (cfg, gnn_cfg, heads_cfg), out_dir, sink,
                                 visuals=sink is not None)
    finally:
        if sink is not None:
            sink.finish()
    log.info("stage 3 done: best %s = %.4f at epoch %d", cfg.loop.monitor, result.best_value, result.best_epoch)
    return result
