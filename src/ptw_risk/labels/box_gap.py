"""
box_gap.py

Distance between oriented box footprints, vectorised with Shapely 2 (spec §7).
0 when the footprints touch or overlap (a collision, spec §7 collisions.py).

Inputs : footprint centres [M, 2] (metres), widths / lengths [M] (metres), yaws [M] (rad)
Outputs: gaps [M] (metres); NaN where any input is NaN
Used by: labels/pair_future.py
"""
from __future__ import annotations

import numpy as np
import shapely

from ptw_risk.common.geometry.boxes3d import CORNER_SIGNS


def footprint_corners_batch(xy_m: np.ndarray, width_m: np.ndarray, length_m: np.ndarray,
                            yaw_rad: np.ndarray) -> np.ndarray:
    """
    Ground corners of many oriented boxes (same corner order as boxes3d.footprint_corners).

    Args:
        xy_m:     [M, 2] centres, metres.
        width_m:  [M] widths, metres.
        length_m: [M] lengths (along the heading), metres.
        yaw_rad:  [M] headings, radians.

    Returns:
        [M, 4, 2] corners, metres.
    """
    half = np.stack([length_m, width_m], axis=-1)[:, None, :] / 2.0  # [M, 1, 2]
    local = CORNER_SIGNS[None, :4, :2] * half  # [M, 4, 2]
    cos, sin = np.cos(yaw_rad)[:, None], np.sin(yaw_rad)[:, None]
    x = local[..., 0] * cos - local[..., 1] * sin
    y = local[..., 0] * sin + local[..., 1] * cos
    return np.stack([x, y], axis=-1) + xy_m[:, None, :]


def footprint_gaps_m(corners_a: np.ndarray, corners_b: np.ndarray) -> np.ndarray:
    """
    Gap between paired footprints.

    Args:
        corners_a, corners_b: [M, 4, 2] corners, metres.

    Returns:
        [M] distance, metres (0 when overlapping, NaN if any corner is NaN).
    """
    valid = ~(np.isnan(corners_a).any(axis=(1, 2)) | np.isnan(corners_b).any(axis=(1, 2)))
    gaps = np.full(len(corners_a), np.nan)
    if valid.any():
        polys_a = shapely.polygons(corners_a[valid])
        polys_b = shapely.polygons(corners_b[valid])
        gaps[valid] = shapely.distance(polys_a, polys_b)
    return gaps
