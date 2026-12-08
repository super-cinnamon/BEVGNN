"""
build_format.py

Top level of the format adapter: one source frame -> the views of one format, with their
calibrations and view tags (spec §9.2). Every format is derived from the same source frame
(spec §9.3). Sampling maps depend only on geometry, so they are planned once per format
and reused for every frame.

Inputs : cube faces {F, R, B, L, U, D: [S, S, C]} or a panorama [Hp, Wp, C]; list[ViewDef]
Outputs: {view name: image or mask}; FormatFrame with calibrations and tags
Used by: formats/run.py, perception/dataset.py, caching/, tracking/ (equirect frames)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptw_risk.formats.config_schema import CubeSourceConfig
from ptw_risk.formats.lean import apply_lean_correction
from ptw_risk.formats.rays import view_rays
from ptw_risk.formats.resample import (IMAGE, MASK, SamplingMap, apply_sampling, plan_cube_sampling,
                                       plan_panorama_sampling)
from ptw_risk.formats.virtual_sensors import ViewDef


@dataclass(frozen=True)
class ViewCalibration:
    """
    Calibration of one view for perception.

    Attributes:
        view:                  view name.
        camera_model:          "pinhole" | "equirect".
        K:                     [3, 3] intrinsics, or None for equirect.
        pose_ego_from_cambody: [4, 4] camera body frame (x fwd, y left, z up) in the ego frame.
        view_tag:              text tag.
    """

    view: str
    camera_model: str
    K: np.ndarray | None
    pose_ego_from_cambody: np.ndarray
    view_tag: str


@dataclass
class FormatFrame:
    """One frame in one format: images per view, the views and their calibrations."""

    images: dict[str, np.ndarray]
    views: list[ViewDef]
    calibrations: dict[str, ViewCalibration]


def plan_views_from_cube(views: list[ViewDef], cube: CubeSourceConfig,
                         source_kind: str = "synthetic_b") -> dict[str, SamplingMap]:
    """Sampling map per view for a cube source (plan once, reuse for every frame)."""
    return {v.view: plan_cube_sampling(apply_lean_correction(view_rays(v), source_kind), cube) for v in views}


def plan_views_from_panorama(views: list[ViewDef], pano_width_px: int, pano_height_px: int,
                             source_kind: str = "real_levelled") -> dict[str, SamplingMap]:
    """Sampling map per view for an equirect panorama source (e.g. real GoPro frames)."""
    return {v.view: plan_panorama_sampling(apply_lean_correction(view_rays(v), source_kind),
                                           pano_width_px, pano_height_px) for v in views}


def resample_views(sources: dict[str, np.ndarray], plans: dict[str, SamplingMap], kind: str) -> dict[str, np.ndarray]:
    """Apply every view's sampling map to the same source frame."""
    return {name: apply_sampling(sources, plan, kind) for name, plan in plans.items()}


def build_format(cube_faces: dict[str, np.ndarray], views: list[ViewDef], cube: CubeSourceConfig,
                 plans: dict[str, SamplingMap] | None = None) -> dict[str, np.ndarray]:
    """
    Resample cube RGB faces into the views of one format (bilinear).

    Args:
        cube_faces: {face name: [S, S, 3] uint8}.
        views:      the format's views (formats.virtual_sensors.load_views).
        cube:       cube source config.
        plans:      precomputed sampling maps (plan_views_from_cube); computed if None.

    Returns:
        {view name: [H, W, 3] uint8}.
    """
    plans = plans if plans is not None else plan_views_from_cube(views, cube)
    return resample_views(cube_faces, plans, IMAGE)


def build_format_masks(cube_masks: dict[str, np.ndarray], views: list[ViewDef], cube: CubeSourceConfig,
                       plans: dict[str, SamplingMap] | None = None) -> dict[str, np.ndarray]:
    """Same as `build_format` for label masks (nearest neighbour; ego / instance masks)."""
    plans = plans if plans is not None else plan_views_from_cube(views, cube)
    return resample_views(cube_masks, plans, MASK)


def view_calibrations(views: list[ViewDef], rig_xyz_m: tuple[float, float, float]) -> dict[str, ViewCalibration]:
    """Calibration of every view (all views share the rig centre `rig_xyz_m`, ego frame, metres)."""
    return {v.view: ViewCalibration(v.view, v.camera_model, v.intrinsics(), v.pose_ego_from_cambody(rig_xyz_m),
                                    v.view_tag) for v in views}


def build_format_frame(cube_faces: dict[str, np.ndarray], views: list[ViewDef], cube: CubeSourceConfig,
                       rig_xyz_m: tuple[float, float, float],
                       plans: dict[str, SamplingMap] | None = None) -> FormatFrame:
    """One frame -> views + calibrations + tags for one format (spec §9.2)."""
    images = build_format(cube_faces, views, cube, plans)
    return FormatFrame(images, views, view_calibrations(views, rig_xyz_m))
