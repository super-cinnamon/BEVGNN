"""
benchmark_report.py

Benchmark report (spec §17, Stage 5): for each format x condition listed in
configs/eval/benchmark.yaml, load the trained Stage 3 run, score the test graphs and
report pair and scene risk metrics overall and per scenario type, and ego-centred pair
metrics (pairs with the ego, pairs near the ego; in-graph and end-to-end, see
evaluation/ego_risk.py). Writes one Markdown report, one CSV per table and (when matplotlib
is installed) a bar chart of pair AP.

Inputs : BenchmarkConfig, MetricsConfig, PathsConfig; run dirs with run_config.yaml + best.pt
Outputs: <paths.runs_root>/<report_dir>/{report.md, pairs.csv, scenes.csv, ego_pairs.csv, pair_ap.png}
Used by: scripts/evaluate.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptw_risk.common.config import PathsConfig, from_dict, load_yaml
from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.evaluation.config_schema import BenchmarkConfig, BenchmarkEntry, MetricsConfig
from ptw_risk.evaluation.ego_risk import attach_gt_geometry, ego_risk_metrics, gt_agent_table, gt_risky_pairs
from ptw_risk.evaluation.predict import PredictionTables, predict_risk
from ptw_risk.evaluation.risk import risk_metrics_by_group

log = get_logger(__name__)


def markdown_table(df: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    """Render a DataFrame (index included) as a GitHub Markdown table."""
    header = ["", *map(str, df.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, row in df.iterrows():
        cells = [float_format.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(index), *cells]) + " |")
    return "\n".join(lines)


def write_report(tables: dict[str, pd.DataFrame], out_dir: Path, title: str) -> Path:
    """
    Write report.md (all tables) and one CSV per table.

    Args:
        tables:  name -> DataFrame.
        out_dir: output directory (created).
        title:   report title.

    Returns:
        Path of report.md.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = [f"# {title}"]
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv")
        sections.append(f"## {name}\n\n{markdown_table(table)}")
    report = out_dir / "report.md"
    report.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    log.info("wrote benchmark report %s", report)
    return report


def maybe_plot_bar(table: pd.DataFrame, column: str, path: Path) -> None:
    """Bar chart of one column per row label, only if matplotlib is importable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.info("matplotlib not installed; skipping figure %s", path)
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    table[column].plot.bar(ax=ax)
    ax.set_ylabel(column)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load_trained_module(run_dir: Path, sample_graph):
    """Rebuild a Stage 3 module from <run_dir>/run_config.yaml and load best.pt."""
    from ptw_risk.model.config_schema import GnnConfig, HeadsConfig
    from ptw_risk.model.losses import RiskLoss
    from ptw_risk.model.risk_model import build_risk_model
    from ptw_risk.training.checkpoints import load_checkpoint
    from ptw_risk.training.stage3_train import RiskTrainingModule, ablation_gnn_config

    run_cfg = load_yaml(run_dir / "run_config.yaml")
    gnn_cfg = ablation_gnn_config(from_dict(GnnConfig, run_cfg["gnn"]), run_cfg["stage3"]["ablation"]["baseline"])
    heads_cfg = from_dict(HeadsConfig, run_cfg["heads"])
    module = RiskTrainingModule(build_risk_model(gnn_cfg, heads_cfg, sample_graph), RiskLoss(heads_cfg.loss))
    load_checkpoint(run_dir / "best.pt", module)
    return module


def predict_scenes(entry: BenchmarkEntry, bench: BenchmarkConfig, paths: PathsConfig) -> PredictionTables:
    """Predictions for every test scene of one entry, tagged with scene name and scenario type."""
    from ptw_risk.training.graph_dataset import graph_cache_dir, load_scene_graphs, make_loader, split_scenes
    from ptw_risk.training.stage3_train import resolve_device

    cache = graph_cache_dir(paths.graph_root, entry.format, entry.model_ver, bench.edge_rule)
    scenario_types = load_scenario_types(Path(paths.data_root) / bench.scenario_types_file)
    device, module, pairs, scenes = resolve_device(bench.device), None, [], []
    for scene in split_scenes(Path(paths.data_root) / bench.splits_file, bench.split):
        graphs = load_scene_graphs(cache, [scene])
        if not graphs:
            continue
        if module is None:
            module = load_trained_module(Path(paths.runs_root) / entry.run_name, graphs[0]).to(device)
        tables = predict_risk(module.risk, make_loader(graphs, bench.batch_size, False, 0), device)
        scenario = scenario_types.get(scene, "unknown")
        pairs.append(tables.pairs.assign(scene_name=scene, scenario_type=scenario))
        scenes.append(tables.scenes.assign(scene_name=scene, scenario_type=scenario))
    return PredictionTables(pd.concat(pairs, ignore_index=True), pd.concat(scenes, ignore_index=True))


def load_scenario_types(path: Path) -> dict[str, str]:
    """{scene name: scenario type} if the file exists, else an empty mapping."""
    if not path.exists():
        log.warning("no scenario-type file %s; every scene is 'unknown'", path)
        return {}
    return dict(read_json(path))


def ego_ground_truth(bench: BenchmarkConfig, paths: PathsConfig) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """
    Ground-truth agents (ego-frame distance) and risky pairs of every test scene (ego_risk.py);
    None (no ego-centred table) when the dataset tables are not there.
    """
    from ptw_risk.common.io.ext_store import read_ext_table
    from ptw_risk.common.tokens import scene_token
    from ptw_risk.training.graph_dataset import split_scenes

    scenes = split_scenes(Path(paths.data_root) / bench.splits_file, bench.split)
    tables = {name: read_ext_table(paths.data_root, name, scenes) for name in ("agent_state", "ego_state", "pair_label")}
    if any(df is None for df in tables.values()):
        log.warning("no agent_state / ego_state / pair_label tables under %s: skipping the ego-centred table",
                    paths.data_root)
        return None
    agents, risky = [], []
    for scene in scenes:
        token = scene_token(scene)
        own = {name: df[df["scene_token"] == token] for name, df in tables.items()}
        scene_agents = gt_agent_table(own)
        agents.append(scene_agents)
        risky.append(gt_risky_pairs(own, scene_agents))
    return pd.concat(agents, ignore_index=True), pd.concat(risky, ignore_index=True)


def entry_tables(entry: BenchmarkEntry, bench: BenchmarkConfig, metrics: MetricsConfig,
                 paths: PathsConfig, ego_gt: tuple[pd.DataFrame, pd.DataFrame] | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """
    Pair and scene metric tables of one entry, indexed by (format, condition, model_ver, run, scenario_type),
    and the ego-centred pair table indexed by (format, condition, model_ver, run, slice) when `ego_gt` is given.
    """
    tables = predict_scenes(entry, bench, paths)
    ego_table = None
    if ego_gt is not None:
        agents, risky = ego_gt
        edges = attach_gt_geometry(tables.pairs.copy(), agents)
        risky = risky[risky["sample_token"].isin(set(tables.scenes["sample_token"]))]
        ego_table = ego_risk_metrics(edges, risky, list(metrics.risk.near_ego_radii_m), metrics.risk.fixed_precisions)
        ego_table.index = pd.MultiIndex.from_tuples(
            [(entry.format, entry.condition, entry.model_ver, entry.run_name, s) for s in ego_table.index],
            names=["format", "condition", "model_ver", "run", "slice"])
    out = []
    for table in (tables.pairs, tables.scenes):
        metric_table = risk_metrics_by_group(table, "scenario_type", metrics.risk.fixed_precisions)
        metric_table.index = pd.MultiIndex.from_tuples(
            [(entry.format, entry.condition, entry.model_ver, entry.run_name, s) for s in metric_table.index],
            names=["format", "condition", "model_ver", "run", "scenario"])
        out.append(metric_table)
    return out[0], out[1], ego_table


def run_benchmark(bench: BenchmarkConfig, metrics: MetricsConfig, paths: PathsConfig) -> Path:
    """
    Evaluate every benchmark entry and write the report.

    Returns:
        Path of report.md.
    """
    pair_tables, scene_tables, ego_tables = [], [], []
    ego_gt = ego_ground_truth(bench, paths)
    for entry in bench.entries:
        log.info("benchmark entry %s / %s / %s", entry.format, entry.condition, entry.model_ver)
        pairs, scenes, ego = entry_tables(entry, bench, metrics, paths, ego_gt)
        pair_tables.append(pairs)
        scene_tables.append(scenes)
        if ego is not None:
            ego_tables.append(ego)
    out_dir = Path(paths.runs_root) / bench.report_dir
    pairs_all, scenes_all = pd.concat(pair_tables), pd.concat(scene_tables)
    sections = {"ego_pairs": pd.concat(ego_tables)} if ego_tables else {}
    report = write_report({**sections, "pairs": pairs_all, "scenes": scenes_all}, out_dir, "PTW risk benchmark")
    overall = pairs_all.xs("all", level="scenario")
    maybe_plot_bar(overall, "ap", out_dir / "pair_ap.png")
    return report
