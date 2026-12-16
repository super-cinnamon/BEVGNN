"""
pair_types.py

Agent-type rules of pair labels (labels.yaml agent_groups, excluded_group_pairs, gap_scale):
- each fine class belongs to a group (pedestrian, ptw, vehicle; anything else is "other");
- pairs of excluded groups (pedestrian-pedestrian by default) are never risky;
- the gap thresholds of a pair (conflict_gap_m and every risk level's max_gap_m) are
  multiplied by the scale of its group pair, given as "a-b" in any order (default 1.0).

Inputs : fine class per instance [N], sender / receiver indices [P], LabelsConfig
Outputs: [P] gap scale, [P] excluded flag
Used by: labels/pair_future.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.labels.config_schema import LabelsConfig

OTHER_GROUP = "other"


def class_groups(categories: np.ndarray, cfg: LabelsConfig) -> np.ndarray:
    """[N] group name per instance from its fine class."""
    to_group = {c: g for g, classes in cfg.agent_groups.items() for c in classes}
    return np.array([to_group.get(str(c), OTHER_GROUP) for c in categories], dtype=object)


def pair_key(a: str, b: str) -> str:
    """Order-free key of a group pair, e.g. pair_key("vehicle", "ptw") == "ptw-vehicle"."""
    return "-".join(sorted((a, b)))


def pair_rules(categories: np.ndarray, senders: np.ndarray, receivers: np.ndarray,
               cfg: LabelsConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Gap scale and exclusion of each pair.

    Example:
        with gap_scale {"vehicle-vehicle": 0.5} and excluded [[pedestrian, pedestrian]]:
        car-car -> (0.5, False), pedestrian-pedestrian -> (1.0, True), car-motorcycle -> (1.0, False)
    """
    groups = class_groups(categories, cfg)
    keys = [pair_key(a, b) for a, b in zip(groups[senders], groups[receivers])]
    scale_by_key = {pair_key(*k.split("-", 1)): float(v) for k, v in cfg.gap_scale.items()}
    excluded_keys = {pair_key(a, b) for a, b in cfg.excluded_group_pairs}
    scale = np.array([scale_by_key.get(k, 1.0) for k in keys], dtype=float)
    excluded = np.array([k in excluded_keys for k in keys], dtype=bool)
    return scale, excluded
