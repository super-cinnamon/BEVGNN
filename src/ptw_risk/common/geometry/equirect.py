"""
equirect.py

Equirectangular (spherical) camera model in the ego / camera *body* frame
(x forward, y left, z up). Conventions (spec §4):

- longitude  lon = atan2(y, x): 0 = forward, positive = left, in (-pi, pi].
- latitude   lat = atan2(z, hypot(x, y)): positive up, in [-pi/2, pi/2].
- pixel      u = W/2 - lon / (2 pi) * W   (forward at W/2, left at W/4, right at 3W/4)
             v = H/2 - lat / pi * H        (up at v = 0)

Boxes crossing the seam (u = 0 = W) use the unwrapped convention: u2 may exceed W.

Inputs : direction vectors [N, 3], lon/lat [N], pixels [N, 2]
Outputs: the same quantities converted; seam helpers
Used by: formats/, matching/, export/mot_tracks.py, perception/camera_models.py
"""
from __future__ import annotations

import numpy as np


def direction_to_lonlat(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Longitude and latitude of direction vectors (need not be unit length).

    Args:
        directions: [N, 3], body frame.

    Returns:
        lon_rad: [N] in (-pi, pi]; lat_rad: [N] in [-pi/2, pi/2].
    """
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    return np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))


def lonlat_to_direction(lon_rad: np.ndarray, lat_rad: np.ndarray) -> np.ndarray:
    """Unit direction vectors [N, 3] (body frame) for longitude / latitude [N]."""
    cos_lat = np.cos(lat_rad)
    return np.stack([cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad)], axis=1)


def lonlat_to_pixel(lon_rad: np.ndarray, lat_rad: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """
    Equirect pixel coordinates of longitude / latitude.

    Args:
        lon_rad, lat_rad: [N] radians.
        width_px, height_px: panorama size.

    Returns:
        uv: [N, 2], u wrapped into [0, W).
    """
    u = width_px / 2.0 - lon_rad / (2.0 * np.pi) * width_px
    v = height_px / 2.0 - lat_rad / np.pi * height_px
    return np.stack([wrap_u(u, width_px), v], axis=1)


def pixel_to_lonlat(uv: np.ndarray, width_px: int, height_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `lonlat_to_pixel`; lon is wrapped to (-pi, pi]."""
    lon = (width_px / 2.0 - uv[:, 0]) / width_px * 2.0 * np.pi
    lat = (height_px / 2.0 - uv[:, 1]) / height_px * np.pi
    return np.arctan2(np.sin(lon), np.cos(lon)), lat


def project_points_equirect(points_body: np.ndarray, width_px: int, height_px: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Project body-frame points onto the panorama.

    Args:
        points_body: [N, 3], metres, body frame of the spherical camera.
        width_px, height_px: panorama size.

    Returns:
        uv:      [N, 2] pixels.
        range_m: [N] straight-line distance (the spherical "depth", spec §10.2).
    """
    lon, lat = direction_to_lonlat(points_body)
    return lonlat_to_pixel(lon, lat, width_px, height_px), np.linalg.norm(points_body, axis=1)


def pixel_to_direction(uv: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """Unit rays [N, 3] (body frame) through panorama pixels [N, 2]."""
    lon, lat = pixel_to_lonlat(uv, width_px, height_px)
    return lonlat_to_direction(lon, lat)


def wrap_u(u_px: np.ndarray, width_px: int) -> np.ndarray:
    """Wrap horizontal pixel coordinates into [0, W)."""
    return np.mod(u_px, width_px)


def unwrap_u_span(u_px: np.ndarray, width_px: int) -> tuple[float, float]:
    """
    Smallest horizontal interval [u1, u2] covering points on the panorama (seam-aware).

    Points of one object can straddle the seam (some near u = 0, some near u = W). We find
    the largest empty gap between sorted u values; the covering interval is its complement.
    If the interval crosses the seam, u1 is in [0, W) and u2 > W (spec §6.4 convention).

    Args:
        u_px:     [N] wrapped u coordinates in [0, W).
        width_px: panorama width.

    Returns:
        (u1, u2) with 0 <= u1 < W and u1 <= u2 < u1 + W.
    """
    u_sorted = np.sort(np.asarray(u_px, dtype=float))
    gaps = np.diff(np.concatenate([u_sorted, [u_sorted[0] + width_px]]))
    largest = int(np.argmax(gaps))
    u1 = u_sorted[(largest + 1) % len(u_sorted)]
    u2 = u_sorted[largest]
    if u2 < u1:
        u2 += width_px
    return float(u1), float(u2)
