"""
config_schema.py

Typed schema of configs/matching.yaml (spec §12).

Inputs : configs/matching.yaml
Outputs: MatchingConfig
Used by: matching/, caching/run_matching_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class MatchingConfig:
    """Thresholds and equirect geometry used for matching."""

    query_track_min_iou: float
    query_gt_max_dist_m: float
    equirect_width_px: int
    equirect_height_px: int
    camera_xyz_m: tuple[float, float, float]


def load_matching_config(path: str = "matching.yaml") -> MatchingConfig:
    """Load configs/matching.yaml."""
    return load_config(path, MatchingConfig)
