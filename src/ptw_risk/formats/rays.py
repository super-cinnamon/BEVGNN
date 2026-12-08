"""
rays.py

Unit ray of every output pixel of a view, expressed in the rig frame (the level ego
orientation, origin at the 360 rig centre). Pinhole and equirect views are supported.

Inputs : ViewDef
Outputs: rays [H, W, 3] (unit vectors, rig frame: x forward, y left, z up)
Used by: formats/resample.py, formats/build_format.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.equirect import pixel_to_direction
from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY
from ptw_risk.common.geometry.pinhole import pixel_centre_grid, unproject_pixels
from ptw_risk.common.geometry.rotations import ypr_to_matrix
from ptw_risk.formats.virtual_sensors import EQUIRECT, PINHOLE, ViewDef


def body_rays(view: ViewDef) -> np.ndarray:
    """
    Rays [H * W, 3] in the view's own body frame (x fwd, y left, z up), row-major pixels.
    """
    uv = pixel_centre_grid(view.width_px, view.height_px)
    if view.camera_model == PINHOLE:
        rays_optical = unproject_pixels(view.intrinsics(), uv)
        return rays_optical @ R_OPTICAL_FROM_BODY  # row form of R^T: optical -> body
    if view.camera_model == EQUIRECT:
        return pixel_to_direction(uv, view.width_px, view.height_px)
    raise ValueError(f"unknown camera model {view.camera_model!r}")


def view_rays(view: ViewDef) -> np.ndarray:
    """
    Rays of every pixel of a view in the rig frame.

    Args:
        view: view definition (its yaw / pitch orient it in the rig frame).

    Returns:
        rays: [H, W, 3] unit vectors.
    """
    rot = ypr_to_matrix(view.yaw_rad, view.pitch_rad, 0.0)  # body -> rig
    rays = body_rays(view) @ rot.T
    return rays.reshape(view.height_px, view.width_px, 3)
