"""
ego_pose.py

Ego pose and velocity of a real recording from GPS (spec §18), resampled at the frame
times. Global frame for real data: local tangent plane at the first GPS fix, x east,
y north, z up (right-handed, metres). Yaw from the GPS track direction, held when the
bike is too slow for a reliable heading.

Inputs : GPS DataFrame (telemetry.py), frame times (s), RealDataConfig
Outputs: DataFrame [t_s, x_m, y_m, z_m, yaw_rad, speed_mps, accel_mps2, yaw_rate_rps]
Used by: real_data/write_tables.py, real_data/ingest.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.real_data.config_schema import RealDataConfig

# Mean Earth radius (IUGG), metres: a physical constant, not a tunable.
EARTH_RADIUS_M = 6_371_008.8


def latlon_to_local_m(lat_deg: np.ndarray, lon_deg: np.ndarray, lat0_deg: float, lon0_deg: float) -> np.ndarray:
    """
    Local east / north coordinates (equirectangular approximation, accurate over a few km).

    Args:
        lat_deg, lon_deg: [N] WGS84 degrees.
        lat0_deg, lon0_deg: origin, degrees.

    Returns:
        [N, 2] (east_m, north_m).

    Example:
        0.001 deg of latitude north of the origin is ~111.2 m north.
    """
    lat0 = np.deg2rad(lat0_deg)
    east = np.deg2rad(np.asarray(lon_deg) - lon0_deg) * np.cos(lat0) * EARTH_RADIUS_M
    north = np.deg2rad(np.asarray(lat_deg) - lat0_deg) * EARTH_RADIUS_M
    return np.stack([east, north], axis=1)


def resample(t_src_s: np.ndarray, values: np.ndarray, t_dst_s: np.ndarray) -> np.ndarray:
    """Linear interpolation of values [N] or [N, d] from t_src [N] onto t_dst [M] (clamped at the ends)."""
    if values.ndim == 1:
        return np.interp(t_dst_s, t_src_s, values)
    return np.stack([np.interp(t_dst_s, t_src_s, values[:, i]) for i in range(values.shape[1])], axis=1)


def velocity_from_positions(pos_m: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Central-difference velocity [N, 2] (one-sided at the ends) of positions [N, 2]."""
    if len(t_s) < 2:
        return np.zeros_like(pos_m)
    return np.stack([np.gradient(pos_m[:, i], t_s) for i in range(pos_m.shape[1])], axis=1)


def heading_with_hold(vel_mps: np.ndarray, min_speed_mps: float) -> np.ndarray:
    """
    Yaw [N] (radians, east = 0, counter-clockwise) from velocity, held while slow.

    Before the first fast sample, the first valid heading is used (0 if never fast).
    """
    speed = np.linalg.norm(vel_mps, axis=1)
    raw = np.arctan2(vel_mps[:, 1], vel_mps[:, 0])
    fast = speed >= min_speed_mps
    if not fast.any():
        return np.zeros(len(vel_mps))
    yaw = np.empty(len(vel_mps))
    current = raw[np.argmax(fast)]
    for i in range(len(vel_mps)):
        current = raw[i] if fast[i] else current
        yaw[i] = current
    return yaw


def ego_pose_table(gps: pd.DataFrame, frame_times_s: np.ndarray, cfg: RealDataConfig) -> pd.DataFrame:
    """
    Ego pose at every frame time.

    Args:
        gps:           telemetry GPS table (t_s, lat_deg, lon_deg, alt_m, ...).
        frame_times_s: [M] frame times, seconds since video start.
        cfg:           real-data config (min_speed_for_yaw_mps).

    Returns:
        DataFrame [t_s, x_m, y_m, z_m, yaw_rad, speed_mps, accel_mps2, yaw_rate_rps]; z is the
        GPS altitude relative to the first fix.
    """
    t_gps = gps["t_s"].to_numpy()
    local = latlon_to_local_m(gps["lat_deg"], gps["lon_deg"], gps["lat_deg"].iloc[0], gps["lon_deg"].iloc[0])
    pos = resample(t_gps, local, frame_times_s)
    z = resample(t_gps, gps["alt_m"].to_numpy() - gps["alt_m"].iloc[0], frame_times_s)
    vel = velocity_from_positions(pos, frame_times_s)
    speed = np.linalg.norm(vel, axis=1)
    yaw = heading_with_hold(vel, cfg.min_speed_for_yaw_mps)
    accel = np.gradient(speed, frame_times_s) if len(speed) > 1 else np.zeros_like(speed)
    yaw_rate = np.gradient(np.unwrap(yaw), frame_times_s) if len(yaw) > 1 else np.zeros_like(yaw)
    return pd.DataFrame({"t_s": frame_times_s, "x_m": pos[:, 0], "y_m": pos[:, 1], "z_m": z, "yaw_rad": yaw,
                         "speed_mps": speed, "accel_mps2": accel, "yaw_rate_rps": yaw_rate})
