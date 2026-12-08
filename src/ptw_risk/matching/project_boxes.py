"""
project_boxes.py

Projects Qwen-Drive 3D boxes (ego frame) onto the equirectangular panorama and returns
the enclosing 2D box of the 8 projected corners, unwrapped across the seam (spec §12).

The equirect frame is level (spec §4), so ego -> camera body is a pure translation by the
camera position. Projecting only the corners is the usual approximation; edges of a box
that cross a pole are not handled (agents are near the horizon).

Inputs : boxes [Q, 10] (common/records.py layout, ego frame), camera position (m), panorama size
Outputs: 2D boxes [Q, 4] (x1, y1, x2, y2) pixels, x2 may exceed W
Used by: query_track_match.py, caching/run_matching_cache.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.boxes3d import box_corners
from ptw_risk.common.geometry.equirect import project_points_equirect, unwrap_u_span
from ptw_risk.common.records import BOX_COS, BOX_H, BOX_L, BOX_SIN, BOX_W, BOX_X, BOX_Z


def box10_corners(box: np.ndarray) -> np.ndarray:
    """
    Corners [8, 3] (ego frame, metres) of one [10] box in the FrameQueries layout.
    """
    yaw_rad = float(np.arctan2(box[BOX_SIN], box[BOX_COS]))
    return box_corners(box[BOX_X:BOX_Z + 1], box[BOX_W:BOX_H + 1], yaw_rad)


def corners_to_equirect_box(corners_cam: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """
    Enclosing 2D box of points on the panorama.

    Args:
        corners_cam: [8, 3] points in the camera body frame, metres.
        width_px, height_px: panorama size.

    Returns:
        [4] (u1, v1, u2, v2), u2 may exceed W when the box crosses the seam.
    """
    uv, _ = project_points_equirect(corners_cam, width_px, height_px)
    u1, u2 = unwrap_u_span(uv[:, 0], width_px)
    return np.array([u1, uv[:, 1].min(), u2, uv[:, 1].max()])


def project_boxes_equirect(boxes: np.ndarray, camera_xyz_m: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """
    Project 3D boxes to 2D equirect boxes.

    Args:
        boxes:        [Q, 10] ego-frame boxes (common/records.py layout).
        camera_xyz_m: [3] 360 camera centre in the ego frame, metres.
        width_px, height_px: panorama size.

    Returns:
        [Q, 4] (x1, y1, x2, y2) pixels.
    """
    out = np.zeros((len(boxes), 4))
    for q, box in enumerate(boxes):
        corners_cam = box10_corners(box) - np.asarray(camera_xyz_m, dtype=float)
        out[q] = corners_to_equirect_box(corners_cam, width_px, height_px)
    return out
