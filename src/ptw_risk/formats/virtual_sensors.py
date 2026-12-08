"""
virtual_sensors.py

View definitions of every format (spec §9.1), built from configs/formats/*.yaml, and the
`virtual_sensor` table rows (spec §6.3). A view is a virtual camera centred on the 360 rig:
pinhole (K matrix) or equirect (full sphere).

Inputs : format name, condition ("budget" | "native")
Outputs: list[ViewDef]; DataFrame with common.schemas.VIRTUAL_SENSOR_COLUMNS
Used by: formats/build_format.py, perception/ (calibrations, view tags), matching/, caching/
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.frames import camera_pose_in_ego
from ptw_risk.common.geometry.pinhole import intrinsics_from_fov
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.schemas import VIRTUAL_SENSOR_COLUMNS
from ptw_risk.formats.config_schema import (BudgetConfig, FormatConfig, ImageSize, ViewSpec, load_budget,
                                            load_format_config)

log = get_logger(__name__)

CONDITIONS = ("budget", "native")
PINHOLE, EQUIRECT = "pinhole", "equirect"


@dataclass(frozen=True)
class ViewDef:
    """
    One virtual camera of a format.

    Attributes:
        format_name:  e.g. "nuscenes6".
        view:         e.g. "front", "back_left", "panorama".
        camera_model: "pinhole" | "equirect".
        yaw_rad:      right-handed, 0 = forward, + = left.
        pitch_rad:    right-handed, + = nose down.
        hfov_rad:     horizontal field of view (2 pi for equirect).
        width_px, height_px: image size.
        view_tag:     text tag given to Qwen-Drive.
    """

    format_name: str
    view: str
    camera_model: str
    yaw_rad: float
    pitch_rad: float
    hfov_rad: float
    width_px: int
    height_px: int
    view_tag: str

    def intrinsics(self) -> np.ndarray | None:
        """K [3, 3] for a pinhole view (square pixels, centred principal point); None for equirect."""
        if self.camera_model != PINHOLE:
            return None
        return intrinsics_from_fov(self.width_px, self.height_px, self.hfov_rad)

    def pose_ego_from_cambody(self, rig_xyz_m: tuple[float, float, float]) -> np.ndarray:
        """
        Pose [4, 4] of the camera body frame (x fwd, y left, z up) in the ego frame.

        Args:
            rig_xyz_m: 360 rig centre in the ego frame, metres (all views share it).
        """
        return camera_pose_in_ego(rig_xyz_m, self.yaw_rad, self.pitch_rad)


def view_size(fmt: FormatConfig, budget: BudgetConfig, condition: str) -> ImageSize:
    """Per-view image size of a format under a condition ("budget" or "native")."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; known: {CONDITIONS}")
    if condition == "native":
        return fmt.native_size
    size = budget.derived_sizes[fmt.format_name]
    if size.views != len(fmt.views):
        raise ValueError(f"budget.yaml lists {size.views} views for {fmt.format_name}, format has {len(fmt.views)}")
    return ImageSize(size.width, size.height)


def view_from_spec(fmt: FormatConfig, spec: ViewSpec, size: ImageSize) -> ViewDef:
    """Build a ViewDef from its YAML spec (degrees -> radians)."""
    return ViewDef(format_name=fmt.format_name, view=spec.view, camera_model=fmt.camera_model,
                   yaw_rad=float(np.deg2rad(spec.yaw_deg)), pitch_rad=float(np.deg2rad(spec.pitch_deg)),
                   hfov_rad=float(np.deg2rad(spec.hfov_deg)), width_px=size.width, height_px=size.height,
                   view_tag=spec.view_tag)


def load_views(format_name: str, condition: str = "budget") -> list[ViewDef]:
    """
    View definitions of a format.

    Args:
        format_name: one of nuscenes6, cube4, wide4, equirect.
        condition:   "budget" (matched pixel budget, default) or "native".

    Returns:
        list of ViewDef in config order.
    """
    fmt = load_format_config(format_name)
    size = view_size(fmt, load_budget(), condition)
    return [view_from_spec(fmt, spec, size) for spec in fmt.views]


def total_pixels(views: list[ViewDef]) -> int:
    """Sum of width x height over views."""
    return int(sum(v.width_px * v.height_px for v in views))


def virtual_sensor_rows(views: list[ViewDef]) -> pd.DataFrame:
    """`virtual_sensor` table rows (VIRTUAL_SENSOR_COLUMNS) of a list of views."""
    rows = [{"format": v.format_name, "view": v.view, "camera_model": v.camera_model, "yaw_rad": v.yaw_rad,
             "pitch_rad": v.pitch_rad, "fov_rad": v.hfov_rad, "width_px": v.width_px, "height_px": v.height_px,
             "view_tag": v.view_tag} for v in views]
    return pd.DataFrame(rows, columns=VIRTUAL_SENSOR_COLUMNS)
