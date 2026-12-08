"""
hungarian.py

Thin wrapper on `scipy.optimize.linear_sum_assignment` that also rejects assigned pairs
whose cost exceeds a threshold (spec §12).

Inputs : cost matrix [R, C]
Outputs: matched row and column indices [K]
Used by: query_track_match.py, query_gt_match.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(cost: np.ndarray, max_cost: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Minimum-total-cost one-to-one assignment, then drop pairs with cost > max_cost.

    Rejection happens after the optimal assignment (not before), matching the usual
    tracking-by-detection practice.

    Args:
        cost:     [R, C] cost matrix (rows and columns may differ in size; may be empty).
        max_cost: pairs with cost strictly above this are rejected.

    Returns:
        rows: [K] int, cols: [K] int, matched index pairs.

    Example:
        >>> assign(np.array([[1., 2., 8.], [8., 5., 2.], [3., 9., 9.]]), 10.0)
        (array([0, 1, 2]), array([1, 2, 0]))   # total 7
    """
    if cost.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    rows, cols = linear_sum_assignment(cost)
    keep = cost[rows, cols] <= max_cost
    return rows[keep], cols[keep]


def assignment_vector(n_rows: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """
    Per-row matched column, -1 where unmatched.

    Args:
        n_rows: number of rows of the cost matrix.
        rows, cols: output of `assign`.

    Returns:
        [n_rows] int.
    """
    out = np.full(n_rows, -1, dtype=int)
    out[rows] = cols
    return out
