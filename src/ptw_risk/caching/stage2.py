"""
stage2.py

Top-level Stage 2 for one scene and one perception format (spec §14, §16): perception
cache -> tracking cache -> matching cache -> graph cache per edge rule -> recall check.
Existing perception / tracking caches are reused.

Inputs : scene name, Runners, Stage2Configs, PathsConfig, scene tables (DataFrames)
Outputs: cache files; graph recall per rule
Used by: scripts/build_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import pandas as pd

from ptw_risk.caching.adapters import Runners
from ptw_risk.caching.cache_paths import (graph_cache_path, matching_cache_path,
                                          perception_cache_path, tracking_cache_path)
from ptw_risk.caching.config_schema import CachingConfig
from ptw_risk.caching.gt_inputs import ego_inputs, gt_samples, lane_lookup, sample_labels
from ptw_risk.caching.oracle_inputs import oracle_scene
from ptw_risk.caching.recall_check import check_graph_recall, graph_recall
from ptw_risk.caching.run_graph_cache import GraphBuildConfig, SceneGraphInputs, run_graph_cache
from ptw_risk.caching.run_matching_cache import load_matching_cache, run_matching_cache
from ptw_risk.caching.run_perception_cache import load_perception_cache, run_perception_cache
from ptw_risk.caching.run_tracking_cache import run_tracking_cache
from ptw_risk.common.config import PathsConfig
from ptw_risk.common.io.ext_store import read_ext_table
from ptw_risk.common.io.mot_io import read_mot
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.tokens import scene_token
from ptw_risk.matching.config_schema import MatchingConfig

log = get_logger(__name__)

SCENE_TABLES = ("agent_state", "ego_state", "pair_label", "action", "lane")


@dataclass(frozen=True)
class OracleSettings:
    """Oracle mode (oracle_inputs.py): graphs from ground-truth agents instead of detections."""

    class_names: list[str]
    map_subdir: str
    n_map_classes: int
    range_m: float


@dataclass(frozen=True)
class Stage2Configs:
    """Configs used by Stage 2 (`oracle` set: ground-truth graphs, no perception / tracking)."""

    caching: CachingConfig
    matching: MatchingConfig
    graph: GraphBuildConfig
    n_actions: int
    oracle: OracleSettings | None = None


def load_dataset_tables(paths: PathsConfig, scenes: list[str]) -> dict[str, pd.DataFrame]:
    """Read the extension tables Stage 2 needs, for the given scenes (common/io/ext_store.py)."""
    tables = {name: read_ext_table(paths.data_root, name, scenes) for name in SCENE_TABLES}
    missing = [name for name, df in tables.items() if df is None]
    if missing:
        raise FileNotFoundError(f"extension tables missing under {paths.data_root}: {missing}")
    return tables


def scene_tables(tables: dict[str, pd.DataFrame], scene: str) -> dict[str, pd.DataFrame]:
    """Rows of one scene in every table (lane has no scene column: filtered by sample)."""
    token = scene_token(scene)
    out = {name: df[df["scene_token"] == token] for name, df in tables.items() if "scene_token" in df}
    samples = set(out["ego_state"]["sample_token"])
    out["lane"] = tables["lane"][tables["lane"]["sample_token"].isin(samples)]
    return out


def sample_order(ego_state: pd.DataFrame) -> list[str]:
    """Sample tokens of a scene in time order."""
    return ego_state.sort_values("t_us")["sample_token"].tolist()


def ensure_caches(scene: str, fmt: str, samples: list[str], runners: Runners, ctx: tuple[Stage2Configs, PathsConfig]) -> None:
    """Run perception and tracking for the scene unless their caches already exist."""
    cfgs, paths = ctx
    perception_path = perception_cache_path(paths.cache_root, fmt, cfgs.caching.model_version, scene)
    if not perception_path.exists():
        run_perception_cache(samples, partial(runners.perceive, fmt, scene), perception_path)
    tracking_path = tracking_cache_path(paths.cache_root, scene)
    if not tracking_path.exists():
        run_tracking_cache(scene, runners.track, tracking_path)


def graph_inputs(scene: str, fmt: str, tables: dict[str, pd.DataFrame], ctx: tuple[Stage2Configs, PathsConfig]) -> SceneGraphInputs:
    """Load perception / tracking caches, match, and assemble SceneGraphInputs."""
    cfgs, paths = ctx
    samples = sample_order(tables["ego_state"])
    lanes = lane_lookup(tables["lane"])
    egos = ego_inputs(samples, tables["ego_state"], tables["agent_state"], lanes)
    frames = load_perception_cache(perception_cache_path(paths.cache_root, fmt, cfgs.caching.model_version, scene))
    tracks = read_mot(tracking_cache_path(paths.cache_root, scene))
    match_path = matching_cache_path(paths.cache_root, fmt, cfgs.caching.model_version, scene)
    run_matching_cache(frames, tracks, gt_samples(tables["agent_state"], egos), cfgs.matching, match_path)
    return SceneGraphInputs(scene_token(scene), frames, load_matching_cache(match_path), egos,
                            sample_labels(samples, tables, cfgs.n_actions), lanes)


def oracle_graph_inputs(scene: str, tables: dict[str, pd.DataFrame], ctx: tuple[Stage2Configs, PathsConfig]) -> SceneGraphInputs:
    """SceneGraphInputs from ground-truth agents (oracle mode); no caches are read or written."""
    cfgs, paths = ctx
    samples = sample_order(tables["ego_state"])
    lanes = lane_lookup(tables["lane"])
    egos = ego_inputs(samples, tables["ego_state"], tables["agent_state"], lanes)
    grid, oracle = cfgs.graph.grid, cfgs.oracle
    frames, matches = oracle_scene(tables["agent_state"], egos, oracle.class_names, data_root=paths.data_root,
                                   map_subdir=oracle.map_subdir, map_shape=grid.shape,
                                   n_map_classes=oracle.n_map_classes, query_dim=cfgs.graph.features.query_dim,
                                   range_m=oracle.range_m)
    return SceneGraphInputs(scene_token(scene), frames, matches, egos,
                            sample_labels(samples, tables, cfgs.n_actions), lanes)


def run_scene(scene: str, fmt: str, runners: Runners, tables: dict[str, pd.DataFrame],
              ctx: tuple[Stage2Configs, PathsConfig]) -> dict[str, float]:
    """
    Stage 2 for one scene and format.

    Args:
        scene:   scene name.
        fmt:     perception format (caching.yaml: formats).
        runners: perception / tracking runners.
        tables:  dataset tables (all scenes; filtered here).
        ctx:     (Stage2Configs, PathsConfig).

    Returns:
        edge rule -> graph recall of risky pairs for this scene.
    """
    cfgs, paths = ctx
    own = scene_tables(tables, scene)
    if cfgs.oracle is not None:
        inputs = oracle_graph_inputs(scene, own, ctx)
    else:
        ensure_caches(scene, fmt, sample_order(own["ego_state"]), runners, ctx)
        inputs = graph_inputs(scene, fmt, own, ctx)
    recall = {}
    for rule in cfgs.caching.edge_rules:
        graph_cfg = replace(cfgs.graph, builder=replace(cfgs.graph.builder, edge_rule=rule))
        out = graph_cache_path(paths.graph_root, fmt, cfgs.caching.model_version, rule, scene)
        graphs = run_graph_cache(inputs, graph_cfg, out)
        check_graph_recall(graphs, cfgs.caching.risky_recall_min, f"{scene}/{fmt}/{rule}")
        recall[rule] = graph_recall(graphs)
    return recall


def run_scenes(scenes: list[str], fmt: str, runners: Runners, ctx: tuple[Stage2Configs, PathsConfig]) -> dict[str, dict[str, float]]:
    """
    Stage 2 for several scenes of one format (loads the dataset tables once).

    Returns:
        scene -> edge rule -> graph recall of risky pairs.
    """
    tables = load_dataset_tables(ctx[1], scenes)
    return {scene: run_scene(scene, fmt, runners, tables, ctx) for scene in scenes}
