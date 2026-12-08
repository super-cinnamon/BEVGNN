"""
stage3_train.py

Stage 3 (spec §16): train the history encoder, GNN, heads and loss weights on cached
graphs. Perception is not run. All ablations are config switches (configs/training/stage3.yaml):
edge rule and format (which cache is read), no-edge / categorical-edge baselines, with or
without query vectors, and the data fraction for learning curves.

Inputs : Stage3Config, PathsConfig, model configs
Outputs: <paths.runs_root>/<run_name>/{best.pt, last.pt, history.json, run_config.yaml}
Used by: scripts/train_risk.py
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

from ptw_risk.common.config import PathsConfig, write_run_config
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


def make_evaluator(device: torch.device):
    """evaluate(module, loader) -> {val_pair_ap, val_scene_ap}, for training/loop.py."""
    def evaluate(module: RiskTrainingModule, loader: Iterable) -> dict[str, float]:
        tables = predict_risk(module.risk, loader, device)
        pair_ap = average_precision(tables.pairs.score.to_numpy(), tables.pairs.label.to_numpy())
        scene_ap = average_precision(tables.scenes.score.to_numpy(), tables.scenes.label.to_numpy())
        return {"val_pair_ap": pair_ap, "val_scene_ap": scene_ap}
    return evaluate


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
                    out_dir: Path) -> FitResult:
    """
    Build the model for the configured ablation and fit it.

    Args:
        train_graphs, val_graphs: lists of PyG Data (spec §13.4).
        configs: (stage 3, GNN, heads) configs.
        out_dir: run directory.
    """
    cfg, gnn_cfg, heads_cfg = configs
    if not train_graphs:
        raise ValueError("no training graphs")
    device = resolve_device(cfg.device)
    risk = build_risk_model(ablation_gnn_config(gnn_cfg, cfg.ablation.baseline), heads_cfg, train_graphs[0])
    module = RiskTrainingModule(risk, RiskLoss(heads_cfg.loss)).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    parts = LoopParts(optimizer,
                      make_loader(train_graphs, cfg.batch_size, True, cfg.num_workers),
                      make_loader(val_graphs, cfg.batch_size, False, cfg.num_workers),
                      make_train_step(device), make_evaluator(device))
    return fit(module, parts, cfg.loop, out_dir)


def run_stage3(cfg: Stage3Config, paths: PathsConfig, gnn_cfg: GnnConfig, heads_cfg: HeadsConfig) -> FitResult:
    """
    Full Stage 3 run: seed, load graphs, train, write the resolved config.

    Returns:
        FitResult (best epoch and validation metric).
    """
    seed_everything(cfg.seed)
    out_dir = Path(paths.runs_root) / cfg.run_name
    write_run_config({"stage3": cfg, "gnn": gnn_cfg, "heads": heads_cfg, "paths": paths}, out_dir)
    train_graphs = load_split_graphs(cfg, paths, cfg.train_split, cfg.data_fraction)
    val_graphs = load_split_graphs(cfg, paths, cfg.val_split, 1.0)
    result = train_on_graphs(train_graphs, val_graphs, (cfg, gnn_cfg, heads_cfg), out_dir)
    log.info("stage 3 done: best %s = %.4f at epoch %d", cfg.loop.monitor, result.best_value, result.best_epoch)
    return result
