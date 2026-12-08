"""
ego_node.py

The ego node, built from `ego_state` / IMU, never from detections (spec §13.1, §19):
position at the ego origin, heading 0 (level ego frame), velocity (speed, 0), query
vector zeros, class probabilities zeros, confidence 1, is_ego = 1.

Inputs : ego speed (m/s), ego size (w, l, m), map probabilities under the ego [M]
Outputs: one-row FrameAgents fields (dict of arrays with leading dimension 1)
Used by: agents_from_queries.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EgoInputs:
    """
    Ego quantities for one sample.

    Attributes:
        sample_token:         sample token.
        pose_global_from_ego: [4, 4] level global pose of the ego frame.
        speed_mps:            forward speed, m/s (ego_state.speed_mps).
        size_wl_m:            [2] (width, length) of the ego vehicle, metres.
        road_id, lane_id:     ego lane, or None if unknown.
    """

    sample_token: str
    pose_global_from_ego: np.ndarray
    speed_mps: float
    size_wl_m: np.ndarray
    road_id: int | None = None
    lane_id: int | None = None


def ego_row(ego: EgoInputs, map_probs_ego: np.ndarray, query_dim: int, n_classes: int,
            ego_track_id: int) -> dict[str, np.ndarray]:
    """
    Per-agent arrays (length 1) of the ego node.

    Args:
        ego:           ego inputs.
        map_probs_ego: [M] map-class probabilities at the ego origin.
        query_dim:     D, size of query vectors.
        n_classes:     C, number of fine classes.
        ego_track_id:  reserved track id of the ego (features.yaml: ego_track_id).

    Returns:
        dict of FrameAgents per-agent fields, each with leading dimension 1.
    """
    lane_known = ego.road_id is not None and ego.lane_id is not None
    return {
        "track_id": np.array([ego_track_id]),
        "pos_m": np.zeros((1, 2)),
        "vel_mps": np.array([[ego.speed_mps, 0.0]]),
        "yaw_rad": np.zeros(1),
        "size_wl_m": np.asarray(ego.size_wl_m, float).reshape(1, 2),
        "query": np.zeros((1, query_dim), np.float32),
        "class_probs": np.zeros((1, n_classes), np.float32),
        "conf": np.ones(1),
        "map_probs": np.asarray(map_probs_ego, np.float32).reshape(1, -1),
        "has_history": np.ones(1, bool),  # ego velocity comes from ego_state, always known
        "is_ego": np.ones(1, bool),
        "gt_token": np.array([""], dtype=object),
        "road_id": np.array([ego.road_id if lane_known else -1]),
        "lane_id": np.array([ego.lane_id if lane_known else 0]),
        "lane_known": np.array([lane_known]),
    }
