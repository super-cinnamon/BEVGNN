"""
spawn_geometry.py

Places actors relative to the ego. Scenario plans give offsets in the right-handed ego
frame (x forward, y left, yaw positive to the left, spec §4); CARLA needs left-handed
world transforms. This module does that inverse conversion (the forward conversion lives
in common/geometry/carla_frames.py).

Inputs : ego CARLA location (m) and yaw (deg), ego-frame offsets (m, rad)
Outputs: CARLA world location (m) and yaw (deg); right-handed velocity -> CARLA velocity
Used by: generation/scenario_runner.py, generation/lean_pose.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.carla_frames import carla_vector_to_rh


def rh_vector_to_carla(vec_rh: np.ndarray) -> np.ndarray:
    """Right-handed vector [3] -> CARLA vector [3] (y -> -y; the mirror is its own inverse)."""
    return carla_vector_to_rh(*vec_rh)


def ego_offset_to_carla(ego_loc_carla: np.ndarray, ego_yaw_deg_carla: float,
                        offset_x_m: float, offset_y_m: float) -> np.ndarray:
    """
    CARLA world location of a point given in the ego frame.

    Args:
        ego_loc_carla:     [3] ego location, CARLA world, metres.
        ego_yaw_deg_carla: ego yaw, CARLA degrees.
        offset_x_m:        forward offset, metres (ego frame).
        offset_y_m:        left offset, metres (ego frame, right-handed).

    Returns:
        [3] CARLA world location (z copied from the ego).

    Example:
        Ego at the origin, CARLA yaw 0: a point 2 m to the left is CARLA (0, -2, 0).
    """
    yaw_rh = -np.deg2rad(ego_yaw_deg_carla)
    c, s = np.cos(yaw_rh), np.sin(yaw_rh)
    ego_rh = carla_vector_to_rh(*ego_loc_carla)
    point_rh = ego_rh + np.array([c * offset_x_m - s * offset_y_m, s * offset_x_m + c * offset_y_m, 0.0])
    return rh_vector_to_carla(point_rh)


def ego_relative_yaw_to_carla(ego_yaw_deg_carla: float, offset_yaw_rad: float) -> float:
    """
    CARLA world yaw (deg) of a heading given relative to the ego (right-handed, rad).

    Example:
        Ego CARLA yaw 0; a heading +pi/2 (to the ego's left) is CARLA yaw -90.
    """
    return float(ego_yaw_deg_carla - np.rad2deg(offset_yaw_rad))


def heading_velocity_carla(yaw_deg_carla: float, speed_mps: float) -> np.ndarray:
    """CARLA world velocity [3] of an actor moving forward along a CARLA yaw at `speed_mps`."""
    yaw = np.deg2rad(yaw_deg_carla)
    return np.array([np.cos(yaw) * speed_mps, np.sin(yaw) * speed_mps, 0.0])
