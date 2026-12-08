"""
pixel_density.py

Pixels per radian that each view needs versus what the source provides (spec §9.2, §9.3).
With 1024 px cube faces (512 px/rad) the 70-degree nuScenes-like views need about
640 px/rad (~1.25x upsampling): this is logged, not hidden.

Inputs : ViewDef, CubeSourceConfig or panorama width
Outputs: ratios needed / available; warnings in the log
Used by: formats/build_format.py, formats/run.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.formats.config_schema import CubeSourceConfig
from ptw_risk.formats.virtual_sensors import PINHOLE, ViewDef

log = get_logger(__name__)


def required_px_per_rad(view: ViewDef) -> float:
    """Pixels per radian at the view centre: focal length (pinhole) or W / 2 pi (equirect)."""
    if view.camera_model == PINHOLE:
        return float(view.intrinsics()[0, 0])
    return view.width_px / (2.0 * np.pi)


def cube_px_per_rad(cube: CubeSourceConfig) -> float:
    """Pixels per radian at the centre of a cube face: (S / 2) / tan(fov / 2)."""
    return (cube.face_size_px / 2.0) / float(np.tan(np.deg2rad(cube.fov_deg) / 2.0))


def panorama_px_per_rad(width_px: int) -> float:
    """Pixels per radian of an equirect source panorama of width `width_px`."""
    return width_px / (2.0 * np.pi)


def check_view_density(view: ViewDef, available_px_per_rad: float, warn_ratio: float) -> float:
    """
    Ratio needed / available for one view; logs a warning when it exceeds `warn_ratio`.

    Args:
        view:                 output view.
        available_px_per_rad: source density (cube_px_per_rad or panorama_px_per_rad).
        warn_ratio:           cube_source.yaml: upsample_warn_ratio.

    Returns:
        Upsampling ratio (> 1 means upsampling).
    """
    ratio = required_px_per_rad(view) / available_px_per_rad
    if ratio > warn_ratio:
        log.warning("format %s view %s: upsampling %.2fx (needs %.0f px/rad, source has %.0f px/rad)",
                    view.format_name, view.view, ratio, required_px_per_rad(view), available_px_per_rad)
    return ratio


def check_views_density(views: list[ViewDef], available_px_per_rad: float, warn_ratio: float) -> dict[str, float]:
    """Upsampling ratio per view name (see `check_view_density`)."""
    return {v.view: check_view_density(v, available_px_per_rad, warn_ratio) for v in views}
