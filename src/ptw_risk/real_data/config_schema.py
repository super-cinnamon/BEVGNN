"""
config_schema.py

Typed configuration of the real-data ingestion: configs/real_data.yaml.

Inputs : YAML (through common/config.py)
Outputs: RealDataConfig
Used by: every module of real_data/, scripts/ingest_real.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class RealDataConfig:
    """configs/real_data.yaml."""

    ffmpeg_bin: str
    sample_rate_hz: float
    keyframe_every: int
    equirect_width_px: int
    equirect_height_px: int
    jpeg_quality: int
    input_projection: Literal["equirect", "gopro_eac"]
    gopro_eac_filter: str
    yaw_offset_deg: float
    gpmf_stream_index: int
    gpmf_payload_duration_s: float
    accl_axes: list[str]
    gyro_axes: list[str]
    min_speed_for_yaw_mps: float
    camera_height_m: float
    ego_mask_values: list[int]
    event_source: str


def load_real_data_config(path: str = "real_data.yaml") -> RealDataConfig:
    """Load configs/real_data.yaml."""
    return load_config(path, RealDataConfig)
