"""
config_schema.py

Typed schema of configs/dataset/export.yaml.

Inputs : configs/dataset/export.yaml
Outputs: ExportConfig dataclass
Used by: every module of export/, scripts/export.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class MotionConfig:
    """Speed threshold separating moving from stopped / standing agents."""

    moving_speed_mps: float


@dataclass(frozen=True)
class SemanticTagsConfig:
    """CARLA semantic tags (instance PNG R channel)."""

    rider: int
    vehicles: list[int]
    pedestrian: int


@dataclass(frozen=True)
class EgoMaskValues:
    """Pixel values of the ego masks (spec §6.1)."""

    none: int
    ego_vehicle: int
    ego_rider: int


@dataclass(frozen=True)
class MotConfig:
    """Ground-truth MOT track export on the equirect frame."""

    width_px: int
    height_px: int
    max_range_m: float
    min_visible_px: int
    max_box_width_frac: float


@dataclass(frozen=True)
class BevConfig:
    """BEV map rasterisation from OpenDRIVE."""

    sample_step_m: float
    query_margin_m: float
    line_width_m: float
    edge_width_m: float
    paint_order: list[str]
    lane_type_classes: dict[str, str]


@dataclass(frozen=True)
class ExportConfig:
    """configs/dataset/export.yaml."""

    dataset_version: str
    version_dir: str
    sample_period_s: float
    keyframe_every: int
    drop_first_frames: int
    rigs_to_export: list[str]
    image_ext: str
    mask_ext: str
    face_fov_deg: float
    annotation_max_range_m: float
    derive_kinematics_for: list[str]
    gravity_mps2: float
    xodr_dir_name: str
    xodr_scene_file: str
    motion: MotionConfig
    semantic_tags: SemanticTagsConfig
    ego_mask_values: EgoMaskValues
    channel_directions: dict[str, tuple[float, float]]
    channel_match_tolerance_deg: float
    attributes: list[str]
    cycle_classes: list[str]
    mot: MotConfig
    bev: BevConfig


def load_export_config(path: str = "dataset/export.yaml") -> ExportConfig:
    """Load configs/dataset/export.yaml."""
    return load_config(path, ExportConfig)
