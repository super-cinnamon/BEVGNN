"""
run_graph_cache.py

Builds one graph per sample of a scene for one edge rule and caches the list (spec §14):
graphs/<format>/<model_ver>/<rule>/<scene>.pt.

Steps per scene: FrameAgents per sample (agents_from_queries) -> lanes -> track velocities
over the whole scene (Kalman) -> per sample: graph from the last T samples -> labels.

Inputs : SceneGraphInputs (perception + matching caches, ego inputs, optional labels / lanes)
Outputs: list of torch_geometric Data; cache file
Used by: caching/stage2.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch_geometric.data import Data

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import FrameQueries
from ptw_risk.graphs.agents_from_queries import DetectionMatches, agents_from_queries
from ptw_risk.graphs.build_graph import build_graph
from ptw_risk.graphs.config_schema import BuilderConfig, FeaturesConfig
from ptw_risk.graphs.ego_node import EgoInputs
from ptw_risk.graphs.frame_agents import FrameAgents
from ptw_risk.graphs.label_transfer import SampleLabels, attach_labels
from ptw_risk.graphs.lane_relation import attach_lanes
from ptw_risk.graphs.track_velocity import apply_track_velocities

log = get_logger(__name__)


@dataclass
class SceneGraphInputs:
    """
    Everything needed to build a scene's graphs (lists aligned with samples, time order).

    Attributes:
        scene_token: scene token.
        frames:      perception output per sample.
        matches:     matching cache per sample (run_matching_cache.match_sample dicts).
        egos:        EgoInputs per sample.
        labels:      SampleLabels per sample, or None (real data).
        lanes:       sample token -> instance token -> (road_id, lane_id); empty if unknown.
    """

    scene_token: str
    frames: list[FrameQueries]
    matches: list[dict]
    egos: list[EgoInputs]
    labels: list[SampleLabels] | None = None
    lanes: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphBuildConfig:
    """Configs used together when building graphs."""

    builder: BuilderConfig
    features: FeaturesConfig
    grid: BevGrid


def scene_agents(inputs: SceneGraphInputs, cfg: GraphBuildConfig) -> list[FrameAgents]:
    """FrameAgents per sample with lanes and track velocities."""
    agents = []
    for frame, match, ego in zip(inputs.frames, inputs.matches, inputs.egos):
        matches = DetectionMatches(match["track_id"], match["gt_token"])
        sample = agents_from_queries(frame, matches, ego, cfg.grid, cfg.features, cfg.builder.confidence_floor,
                                     cfg.builder)
        agents.append(attach_lanes(sample, inputs.lanes.get(ego.sample_token, {})))
    return apply_track_velocities(agents, cfg.features.kalman)


def build_scene_graphs(inputs: SceneGraphInputs, cfg: GraphBuildConfig) -> list[Data]:
    """
    One graph per sample.

    Returns:
        List of Data (labels attached when inputs.labels is given), time order.
    """
    agents = scene_agents(inputs, cfg)
    history_len = cfg.features.history_len
    graphs = []
    for t in range(len(agents)):
        window = agents[max(0, t - history_len + 1): t + 1]
        data = build_graph(window, cfg.builder, cfg.features, inputs.scene_token)
        if inputs.labels is not None:
            data = attach_labels(data, agents[t], inputs.labels[t])
        graphs.append(data)
    return graphs


def run_graph_cache(inputs: SceneGraphInputs, cfg: GraphBuildConfig, out_path: Path) -> list[Data]:
    """Build a scene's graphs and save them to `out_path` (graph_cache_path)."""
    graphs = build_scene_graphs(inputs, cfg)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, out_path)
    log.info("cached %d graphs (%s) to %s", len(graphs), cfg.builder.edge_rule, out_path)
    return graphs


def load_graph_cache(path: Path) -> list[Data]:
    """Read a scene's cached graphs."""
    return torch.load(path, weights_only=False)
