"""
risk_levels.py

Binary conflict flag and graded risk level of a pair (spec §7):
- y_conflict = min gap < delta (labels.yaml: conflict_gap_m) within the horizon, or a collision;
- risk_level in 0..3 from the ordered rules of labels.yaml (first match wins), a collision
  always gets `collision_level`.

Inputs : min gap [P] (metres), time of minimum [P] (seconds), collision [P] (bool)
Outputs: [P] bool, [P] int
Used by: labels/pair_future.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.labels.config_schema import LabelsConfig


def conflict_flag(min_gap_m: np.ndarray, collision: np.ndarray, conflict_gap_m: float | np.ndarray) -> np.ndarray:
    """
    [P] bool: min gap strictly below `conflict_gap_m` (a scalar or one threshold per pair), or a collision.

    Example:
        >>> conflict_flag(np.array([0.5, 1.0, 3.0]), np.array([False, False, True]), 1.0)
        array([ True, False,  True])
    """
    return (np.asarray(min_gap_m) < conflict_gap_m) | np.asarray(collision, dtype=bool)


def risk_level(min_gap_m: np.ndarray, t_min_s: np.ndarray, collision: np.ndarray, cfg: LabelsConfig,
               gap_scale: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Graded risk level per pair.

    Args:
        min_gap_m: [P] minimum footprint gap within the horizon, metres.
        t_min_s:   [P] time of that minimum after the sample, seconds.
        collision: [P] bool.
        cfg:       labels config (risk_levels, collision_level).
        gap_scale: [P] or scalar multiplier of every rule's max_gap_m (per agent-type pair).

    Returns:
        [P] int levels; 0 when no rule matches.
    """
    levels = np.zeros(len(min_gap_m), dtype=int)
    decided = np.zeros(len(min_gap_m), dtype=bool)
    for rule in cfg.risk_levels:
        match = ~decided & (min_gap_m <= rule.max_gap_m * gap_scale) & (t_min_s <= rule.max_time_s)
        levels[match] = rule.level
        decided |= match
    levels[np.asarray(collision, dtype=bool)] = cfg.collision_level
    return levels
