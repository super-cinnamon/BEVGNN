"""
config_schema.py

Typed configs of the tracking task: configs/tracking/tracker.yaml and yolo_finetune.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: every module of tracking/ and scripts/run_tracker.py, scripts/finetune_yolo.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class EgoFilterConfig:
    """Rule-based ego safety filter thresholds (spec §19.6)."""

    mask_overlap_max: float
    ego_radius_m: float


@dataclass(frozen=True)
class FramesConfig:
    """Where the equirect frames of a scene are (formats/run.py layout)."""

    formats_subdir: str
    format: str
    condition: str
    view: str
    scene_glob: str
    raw_output_subdir: str


@dataclass(frozen=True)
class TrackerConfig:
    """configs/tracking/tracker.yaml."""

    conda_executable: str
    tracker_type: Literal["strongsort", "deepsort"]
    reid_checkpoint: str
    fov_deg: int
    thetas_deg: list[int]
    phis_deg: list[int]
    sub_image_px: int
    score_threshold: float
    nms_threshold: float
    prevent_different_classes_match: bool
    match_across_boundary: bool
    track_yolo_classes: list[int]
    timeout_s: int
    ego_filter: EgoFilterConfig
    use_finetuned_detector: bool
    frames: FramesConfig


@dataclass(frozen=True)
class YoloFinetuneConfig:
    """configs/tracking/yolo_finetune.yaml."""

    ultralytics_version: str
    base_weights: str
    epochs: int
    imgsz: int
    batch: int
    lr0: float
    seed: int
    val_fraction: float
    min_box_px: int
    min_visible_px: int
    ego_mask_values: dict[str, int]
    panorama_formats: list[str]
    formats: list[str]
    condition: str
    formats_subdir: str
    tables_subdir: str
    dataset_subdir: str
    runs_subdir: str


def load_tracker_config(path: str = "tracking/tracker.yaml") -> TrackerConfig:
    """Load the tracker config."""
    return load_config(path, TrackerConfig)


def load_yolo_config(path: str = "tracking/yolo_finetune.yaml") -> YoloFinetuneConfig:
    """Load the YOLO fine-tuning config."""
    return load_config(path, YoloFinetuneConfig)
