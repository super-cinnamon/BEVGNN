"""
config_schema.py

Typed schema of configs/dataset/labels.yaml (spec §7).

Inputs : configs/dataset/labels.yaml
Outputs: LabelsConfig
Used by: every module of labels/, scripts/derive_labels.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class RiskLevelRule:
    """Level `level` applies when min gap <= max_gap_m and time of minimum <= max_time_s."""

    level: int
    max_gap_m: float
    max_time_s: float


@dataclass(frozen=True)
class ActionRules:
    """Thresholds of the rule-based action labeller (labels/actions.py)."""

    stopped_speed_mps: float
    parked_max_scene_speed_mps: float
    turning_yaw_rate_rps: float
    lane_change_window_s: float
    crossing_lane_types: list[str]
    pedestrian_classes: list[str]
    ptw_classes: list[str]
    vehicle_classes: list[str]
    same_direction_max_deg: float
    alongside_longitudinal_m: float
    filtering_lateral_m: float
    overtaking_lateral_m: float
    passing_min_speed_diff_mps: float


@dataclass(frozen=True)
class LabelsConfig:
    """configs/dataset/labels.yaml."""

    label_version: str
    actions: list[str]
    pair_radius_m: float
    horizon_s: float
    time_tolerance_s: float
    keep_incomplete_future: bool
    conflict_gap_m: float
    collision_event_type: str
    collision_level: int
    risk_levels: list[RiskLevelRule]
    action_priority: list[str]
    action_rules: ActionRules
    # Per agent-type pair rules (labels/pair_types.py). Defaults keep the old behaviour.
    agent_groups: dict[str, list[str]] = field(default_factory=dict)
    excluded_group_pairs: list[list[str]] = field(default_factory=list)
    gap_scale: dict[str, float] = field(default_factory=dict)


def load_labels_config(path: str = "dataset/labels.yaml") -> LabelsConfig:
    """Load labels.yaml and check that `action_priority` is a permutation of `actions`."""
    cfg = load_config(path, LabelsConfig)
    if sorted(cfg.action_priority) != sorted(cfg.actions):
        raise ValueError(f"{path}: action_priority must list exactly the actions {cfg.actions}")
    return cfg
