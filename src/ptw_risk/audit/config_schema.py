"""
config_schema.py

Typed schema of configs/dataset/audit.yaml.

Inputs : configs/dataset/audit.yaml
Outputs: AuditConfig dataclass
Used by: audit/ check groups, scripts/audit.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class AuditConfig:
    """configs/dataset/audit.yaml."""

    max_images_checked: int
    max_speed_mps: dict[str, float]
    velocity_consistency_mps: float
    pedestrian_zero_velocity_frac_max: float
    quaternion_norm_tol: float
    level_tol_rad: float
    expected_channels: list[str]
    channel_direction_tol_deg: float
    conflict_rate_range: tuple[float, float]
    max_lean_rad: float
    lean_imu_rmse_warn_rad: float
    min_ego_mask_coverage: float
    unannotated_vehicle_px_max: int


def load_audit_config(path: str = "dataset/audit.yaml") -> AuditConfig:
    """Load configs/dataset/audit.yaml."""
    return load_config(path, AuditConfig)
