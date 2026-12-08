"""
map_under_agent.py

Map-class probabilities of the BEV cell under each agent (spec §13.1). Agents outside the
BEV grid get all-zero probabilities (unknown).

Inputs : map probabilities [M, H, W] (perception map head, grid of configs/dataset/bev_map.yaml),
         agent positions [N, 2] (ego frame, metres)
Outputs: [N, M]
Used by: agents_from_queries.py, ego_node.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.bev_grid import BevGrid, metric_to_cell


def map_probs_under_agents(map_probs: np.ndarray, pos_m: np.ndarray, grid: BevGrid) -> np.ndarray:
    """
    Look up the map-class probabilities at each agent's cell.

    Args:
        map_probs: [M, H, W] probabilities per class and cell.
        pos_m:     [N, 2] ego-frame (x, y), metres.
        grid:      BEV grid geometry matching map_probs.

    Returns:
        [N, M] float32; zeros for agents outside the grid.
    """
    rows, cols, inside = metric_to_cell(grid, np.asarray(pos_m, float).reshape(-1, 2))
    probs = map_probs[:, rows, cols].T.astype(np.float32)  # [N, M]
    probs[~inside] = 0.0
    return probs
