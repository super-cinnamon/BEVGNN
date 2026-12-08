"""
lane_relation.py

Lane relation of an edge, one-hot over (same, adjacent, other, unknown) (spec §13.2).
Lanes are OpenDRIVE (road_id, lane_id) pairs from the map head or the ground-truth `lane`
table. Two lanes are adjacent when they are on the same road and their ids differ by one,
or are -1 / +1 (the two sides of the centre line: OpenDRIVE has no lane 0).

Inputs : per-node road_id [N], lane_id [N], lane_known [N]; edge_index [2, E]
Outputs: one-hot [E, 4]; node lanes attached from a lookup table
Used by: edge_features.py, caching/run_graph_cache.py
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ptw_risk.graphs.frame_agents import FrameAgents

LANE_SAME, LANE_ADJACENT, LANE_OTHER, LANE_UNKNOWN = range(4)
N_LANE_RELATIONS = 4


def lane_relation_ids(road_id: np.ndarray, lane_id: np.ndarray, lane_known: np.ndarray,
                      edge_index: np.ndarray) -> np.ndarray:
    """
    Relation id per edge.

    Args:
        road_id, lane_id: [N] int.
        lane_known:       [N] bool.
        edge_index:       [2, E] (row 0 sender j, row 1 receiver i).

    Returns:
        [E] int in {LANE_SAME, LANE_ADJACENT, LANE_OTHER, LANE_UNKNOWN}.
    """
    j, i = edge_index
    same_road = road_id[j] == road_id[i]
    lane_gap = np.abs(lane_id[j] - lane_id[i])
    across_centre = (lane_id[j] * lane_id[i] == -1)
    rel = np.full(edge_index.shape[1], LANE_OTHER)
    rel[same_road & ((lane_gap == 1) | across_centre)] = LANE_ADJACENT
    rel[same_road & (lane_gap == 0)] = LANE_SAME
    rel[~(lane_known[j] & lane_known[i])] = LANE_UNKNOWN
    return rel


def lane_relation_onehot(road_id: np.ndarray, lane_id: np.ndarray, lane_known: np.ndarray,
                         edge_index: np.ndarray) -> np.ndarray:
    """One-hot [E, 4] float32 of `lane_relation_ids`."""
    rel = lane_relation_ids(road_id, lane_id, lane_known, edge_index)
    return np.eye(N_LANE_RELATIONS, dtype=np.float32)[rel]


def attach_lanes(agents: FrameAgents, lane_by_token: dict[str, tuple[int, int]]) -> FrameAgents:
    """
    Fill road / lane ids of non-ego agents from a token -> (road_id, lane_id) lookup.

    Typically built from the ground-truth `lane` table via the matched ground-truth token;
    unmatched agents stay unknown. The ego lane comes from EgoInputs (ego_node.py).

    Returns:
        Copy of `agents` with road_id, lane_id, lane_known set.
    """
    road_id, lane_id, known = agents.road_id.copy(), agents.lane_id.copy(), agents.lane_known.copy()
    for row, token in enumerate(agents.gt_token):
        if not agents.is_ego[row] and token in lane_by_token:
            road_id[row], lane_id[row] = lane_by_token[token]
            known[row] = True
    return replace(agents, road_id=road_id, lane_id=lane_id, lane_known=known)
