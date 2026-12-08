"""
config_schema.py

Typed schemas of configs/formats/*.yaml: the matched pixel budget, the cube source rig and
one file per format (spec §3.2, §9).

Inputs : configs/formats/{budget,cube_source,<format>}.yaml
Outputs: BudgetConfig, CubeSourceConfig, FormatConfig
Used by: formats/virtual_sensors.py, formats/resample.py, formats/pixel_density.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config

FORMAT_NAMES = ("nuscenes6", "cube4", "wide4", "equirect")


@dataclass(frozen=True)
class BudgetSize:
    """Per-format size under the matched budget."""

    views: int
    width: int
    height: int


@dataclass(frozen=True)
class BudgetConfig:
    """configs/formats/budget.yaml."""

    total_pixels: int
    derived_sizes: dict[str, BudgetSize]
    also_run_native: bool
    budget_tolerance: float


@dataclass(frozen=True)
class ImageSize:
    """Width and height in pixels."""

    width: int
    height: int


@dataclass(frozen=True)
class ViewSpec:
    """One view of a format; angles in degrees (right-handed, yaw + = left, pitch + = down)."""

    view: str
    yaw_deg: float
    pitch_deg: float
    hfov_deg: float
    view_tag: str


@dataclass(frozen=True)
class FormatConfig:
    """configs/formats/<format>.yaml."""

    format_name: str
    camera_model: str
    native_size: ImageSize
    views: list[ViewSpec]


@dataclass(frozen=True)
class CubeFaceSpec:
    """Orientation of one cube face in the rig (= level ego) frame, degrees."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True)
class CubeSourceConfig:
    """configs/formats/cube_source.yaml."""

    face_size_px: int
    fov_deg: float
    faces: dict[str, CubeFaceSpec]
    upsample_warn_ratio: float


def load_budget(path: str = "formats/budget.yaml") -> BudgetConfig:
    """Load the matched pixel budget."""
    return load_config(path, BudgetConfig)


def load_cube_source(path: str = "formats/cube_source.yaml") -> CubeSourceConfig:
    """Load the cube source rig definition."""
    return load_config(path, CubeSourceConfig)


def load_format_config(format_name: str) -> FormatConfig:
    """Load configs/formats/<format_name>.yaml."""
    if format_name not in FORMAT_NAMES:
        raise ValueError(f"unknown format {format_name!r}; known: {FORMAT_NAMES}")
    return load_config(f"formats/{format_name}.yaml", FormatConfig)
