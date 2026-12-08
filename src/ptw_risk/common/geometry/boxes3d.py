"""
boxes3d.py

Oriented 3D boxes: corners, ground footprints and the gap between two footprints.
Box convention (spec §4): centre (x, y, z), size (w, l, h), yaw about +z; the length l is
along the heading (box x axis), the width w across it (box y axis). z is the box centre.

Inputs : box centre [3] (metres), size (w, l, h) (metres), yaw (radians)
Outputs: corners [8, 3], footprint polygons (Shapely), gaps (metres)
Used by: labels/box_gap.py, matching/project_boxes.py, export/
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from ptw_risk.common.geometry.rotations import rot_z

# Unit corner signs (x along length, y along width, z along height). Bottom face first,
# counter-clockwise seen from above starting front-left, then the top face in the same order.
CORNER_SIGNS = np.array([
    [1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1],
    [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
], dtype=float)


def box_corners(center_m: np.ndarray, size_wlh_m: np.ndarray, yaw_rad: float) -> np.ndarray:
    """
    The 8 corners of an oriented box.

    Args:
        center_m:   [3] box centre, metres.
        size_wlh_m: [3] (width, length, height), metres.
        yaw_rad:    heading about +z, radians.

    Returns:
        corners: [8, 3], metres, same frame as `center_m` (order: CORNER_SIGNS).

    Example:
        A 2 m wide, 4 m long box at the origin with yaw 0 has its front-left bottom corner
        at (2, 1, -h/2).
    """
    width, length, height = size_wlh_m
    half = np.array([length, width, height]) / 2.0
    return (CORNER_SIGNS * half) @ rot_z(yaw_rad).T + np.asarray(center_m, dtype=float)


def footprint_corners(center_xy_m: np.ndarray, width_m: float, length_m: float, yaw_rad: float) -> np.ndarray:
    """
    The 4 ground-plane corners [4, 2] of an oriented box, counter-clockwise.

    Args:
        center_xy_m: [2] centre, metres.
        width_m, length_m: box width and length, metres.
        yaw_rad: heading, radians.
    """
    half = np.array([length_m, width_m]) / 2.0
    signs = CORNER_SIGNS[:4, :2]
    rot = rot_z(yaw_rad)[:2, :2]
    return (signs * half) @ rot.T + np.asarray(center_xy_m, dtype=float)


def footprint_polygon(center_xy_m: np.ndarray, width_m: float, length_m: float, yaw_rad: float) -> Polygon:
    """Shapely polygon of the box footprint (see `footprint_corners`)."""
    return Polygon(footprint_corners(center_xy_m, width_m, length_m, yaw_rad))


def footprint_gap_m(poly_a: Polygon, poly_b: Polygon) -> float:
    """
    Distance between two footprints, metres; 0 when they touch or overlap.

    Overlap depth is not measured: collisions are defined as gap <= 0 (spec §7).
    """
    return float(poly_a.distance(poly_b))
