"""
agents_from_queries.py

Turns one sample's perception output (FrameQueries) plus its matching results into
`FrameAgents`: drops detections below the confidence floor, converts boxes and class
logits, looks up map probabilities, and prepends the ego node (row 0).

Velocities of detections start as the box velocities predicted by Qwen-Drive (taken as
absolute velocities in the ego frame); track_velocity.py later replaces them for tracked
agents.

Inputs : FrameQueries, DetectionMatches, EgoInputs, BEV grid, configs
Outputs: FrameAgents (ego frame of the sample)
Used by: caching/run_graph_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.records import BOX_L, BOX_VX, BOX_VY, BOX_W, BOX_X, BOX_Y, FrameQueries
from ptw_risk.graphs.config_schema import FeaturesConfig
from ptw_risk.graphs.config_schema import BuilderConfig
from ptw_risk.graphs.ego_node import EGO_DYNAMICS_DIM, EgoInputs, ego_row
from ptw_risk.graphs.frame_agents import FrameAgents
from ptw_risk.graphs.map_under_agent import map_probs_under_agents


@dataclass
class DetectionMatches:
    """
    Matching results of one sample, aligned with the FrameQueries rows.

    Attributes:
        track_id: [Q] int, tracker id per query (-1 untracked; query_track_match.py).
        gt_token: [Q] object, ground-truth instance token per query ("" unmatched; query_gt_match.py).
    """

    track_id: np.ndarray
    gt_token: np.ndarray


def class_probs_from_logits(logits: np.ndarray, activation: str) -> np.ndarray:
    """
    Class probabilities [Q, C] from logits [Q, C] ("sigmoid" for focal-loss heads, or "softmax").
    """
    if activation == "sigmoid":
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (shifted / shifted.sum(axis=1, keepdims=True)).astype(np.float32)


def detection_rows(frame: FrameQueries, matches: DetectionMatches, grid: BevGrid,
                   cfg: FeaturesConfig) -> dict[str, np.ndarray]:
    """
    Per-agent arrays for all queries of a frame (no filtering).

    Returns:
        dict of FrameAgents per-agent fields, leading dimension Q.
    """
    pos_m = frame.boxes[:, BOX_X:BOX_Y + 1].astype(float)
    n_queries = len(pos_m)
    return {
        "track_id": np.asarray(matches.track_id, int),
        "pos_m": pos_m,
        "vel_mps": frame.boxes[:, BOX_VX:BOX_VY + 1].astype(float),
        "yaw_rad": frame.yaw_rad().astype(float),
        "size_wl_m": frame.boxes[:, [BOX_W, BOX_L]].astype(float),
        "query": frame.queries.astype(np.float32),
        "class_probs": class_probs_from_logits(frame.class_logits, cfg.class_prob_activation),
        "conf": frame.conf.astype(float),
        "map_probs": map_probs_under_agents(frame.map_probs, pos_m, grid),
        "has_history": np.zeros(n_queries, bool),
        "is_ego": np.zeros(n_queries, bool),
        "gt_token": np.asarray(matches.gt_token, dtype=object),
        "road_id": np.full(n_queries, -1),
        "lane_id": np.zeros(n_queries, int),
        "lane_known": np.zeros(n_queries, bool),
        "ego_dyn": np.zeros((n_queries, EGO_DYNAMICS_DIM)),
    }


def keep_detections(pos_m: np.ndarray, conf: np.ndarray, confidence_floor: float,
                    filters: BuilderConfig | None = None) -> np.ndarray:
    """
    [Q] bool: detections kept as graph nodes.

    confidence_floor applies everywhere unless `filters` sets far_confidence_floor, which then
    applies beyond filters.near_radius_m of the ego; filters.range_edge_m drops boxes with
    max(|x|, |y|) at or beyond it (regressions stuck at the edge of the detection range).
    """
    floor = np.full(len(conf), confidence_floor, float)
    keep = np.ones(len(conf), bool)
    if filters is not None:
        if filters.far_confidence_floor is not None:
            far = np.hypot(pos_m[:, 0], pos_m[:, 1]) > filters.near_radius_m
            floor[far] = filters.far_confidence_floor
        if filters.range_edge_m is not None:
            keep &= np.abs(pos_m).max(axis=1) < filters.range_edge_m
    return keep & (conf >= floor)


def agents_from_queries(frame: FrameQueries, matches: DetectionMatches, ego: EgoInputs, grid: BevGrid,
                        cfg: FeaturesConfig, confidence_floor: float,
                        filters: BuilderConfig | None = None) -> FrameAgents:
    """
    Build the FrameAgents of one sample (ego first, then kept detections).

    Args:
        frame:            perception output of the sample.
        matches:          matching results aligned with frame rows.
        ego:              ego inputs of the sample.
        grid:             BEV grid of frame.map_probs.
        cfg:              features config.
        confidence_floor: detections with conf below this are dropped (builder.yaml).
        filters:          builder config with the distance-dependent floor / range-edge filter (keep_detections).

    Returns:
        FrameAgents with N = 1 + kept detections.
    """
    dets = detection_rows(frame, matches, grid, cfg)
    keep = keep_detections(dets["pos_m"], dets["conf"], confidence_floor, filters)
    ego_map = map_probs_under_agents(frame.map_probs, np.zeros((1, 2)), grid)[0]
    ego_fields = ego_row(ego, ego_map, frame.queries.shape[1], frame.class_logits.shape[1], cfg.ego_track_id)
    fields = {name: np.concatenate([ego_fields[name], dets[name][keep]]) for name in ego_fields}
    if frame.llm_feats is not None:  # the ego has no box in its own images: zeros
        llm = np.asarray(frame.llm_feats, np.float32)
        fields["llm_feat"] = np.concatenate([np.zeros((1, llm.shape[1]), np.float32), llm[keep]])
    return FrameAgents(sample_token=ego.sample_token, pose_global_from_ego=ego.pose_global_from_ego, **fields)
