"""
pinhole.py

Pinhole camera model: intrinsic matrix, projection, unprojection to rays. Works in the
optical frame (x right, y down, z forward). Continuous pixel coordinates: the centre of
pixel (i, j) is (i + 0.5, j + 0.5).

Inputs : K [3, 3], optical-frame points [N, 3], pixels [N, 2]
Outputs: pixels, depths, validity flags, unit rays
Used by: formats/rays.py, matching/project_boxes.py, perception/camera_models.py
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def intrinsics_from_fov(width_px: int, height_px: int, hfov_rad: float) -> np.ndarray:
    """
    Intrinsic matrix of an ideal pinhole with square pixels and a centred principal point.

    Args:
        width_px, height_px: image size, pixels.
        hfov_rad:            horizontal field of view, radians.

    Returns:
        K: [3, 3].
    """
    focal_px = (width_px / 2.0) / np.tan(hfov_rad / 2.0)
    return np.array([[focal_px, 0.0, width_px / 2.0], [0.0, focal_px, height_px / 2.0], [0.0, 0.0, 1.0]])


def vfov_from_hfov(width_px: int, height_px: int, hfov_rad: float) -> float:
    """Vertical field of view (radians) of a square-pixel pinhole with horizontal FOV `hfov_rad`."""
    return float(2.0 * np.arctan(np.tan(hfov_rad / 2.0) * height_px / width_px))


def project_points_pinhole(K: np.ndarray, points_optical: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project optical-frame points to pixels.

    Args:
        K:              [3, 3] intrinsics.
        points_optical: [N, 3], metres, optical frame.

    Returns:
        uv:    [N, 2] pixel coordinates (meaningless where not valid).
        depth: [N] forward depth z, metres.
        valid: [N] bool, True where the point is in front of the camera.
    """
    depth = points_optical[:, 2]
    valid = depth > EPS
    safe_depth = np.where(valid, depth, 1.0)
    uv = (points_optical[:, :2] / safe_depth[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, depth, valid


def in_image(uv: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """[N] bool: pixel inside [0, W) x [0, H)."""
    return (uv[:, 0] >= 0) & (uv[:, 0] < width_px) & (uv[:, 1] >= 0) & (uv[:, 1] < height_px)


def unproject_pixels(K: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """
    Unit rays (optical frame) through pixels.

    Args:
        K:  [3, 3] intrinsics.
        uv: [N, 2] pixel coordinates.

    Returns:
        rays: [N, 3] unit vectors, optical frame (z > 0).
    """
    xy = (uv - K[:2, 2]) @ np.linalg.inv(K[:2, :2]).T
    rays = np.concatenate([xy, np.ones((len(uv), 1))], axis=1)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def pixel_centre_grid(width_px: int, height_px: int) -> np.ndarray:
    """
    Pixel-centre coordinates of a full image, row-major.

    Returns:
        uv: [H * W, 2], (u, v) = (col + 0.5, row + 0.5).
    """
    cols, rows = np.meshgrid(np.arange(width_px) + 0.5, np.arange(height_px) + 0.5)
    return np.stack([cols.ravel(), rows.ravel()], axis=1)
