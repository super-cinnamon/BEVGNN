"""
carla_frames.py

The only place where CARLA's left-handed frame is converted to the right-handed frame
used everywhere else (spec §4). CARLA: x forward, y right, z up, angles in degrees.
Ours: x forward, y left, z up, radians.

Rule (spec §4, to verify with a spawned actor, spec §22):
    y -> -y, pitch -> -pitch, yaw -> -yaw, roll unchanged.

Inputs : CARLA locations (m), rotations (deg), velocities (m/s)
Outputs: right-handed positions, yaw/pitch/roll (rad), 4x4 poses
Used by: generation/, export/
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.rotations import ypr_to_matrix


def carla_vector_to_rh(x: float, y: float, z: float) -> np.ndarray:
    """
    Convert a CARLA location, velocity or acceleration to the right-handed frame.

    Args:
        x, y, z: CARLA components (metres, m/s or m/s^2), left-handed.

    Returns:
        [3] right-handed vector (same unit).

    Example:
        An actor 2 m to the *left* of the origin has CARLA y = -2, so ours is y = +2.
    """
    return np.array([x, -y, z], dtype=float)


def carla_rotation_to_rh(pitch_deg: float, yaw_deg: float, roll_deg: float) -> tuple[float, float, float]:
    """
    Convert a CARLA rotation to right-handed yaw, pitch, roll in radians.

    Args:
        pitch_deg, yaw_deg, roll_deg: CARLA `carla.Rotation` fields, degrees.

    Returns:
        (yaw_rad, pitch_rad, roll_rad) for `rotations.ypr_to_matrix`.
    """
    return -np.deg2rad(yaw_deg), -np.deg2rad(pitch_deg), np.deg2rad(roll_deg)


def carla_angular_velocity_to_rh(wx_dps: float, wy_dps: float, wz_dps: float) -> np.ndarray:
    """
    Convert a CARLA angular velocity (deg/s, left-handed) to rad/s, right-handed.

    A mirror (y -> -y) maps an axial vector (wx, wy, wz) to (-wx, wy, -wz). This keeps the
    yaw-rate sign consistent with yaw -> -yaw (spec §4: verify, spec §22).

    Args:
        wx_dps, wy_dps, wz_dps: CARLA angular velocity, degrees per second.

    Returns:
        [3] angular velocity, rad/s.
    """
    return np.deg2rad(np.array([-wx_dps, wy_dps, -wz_dps], dtype=float))


def carla_transform_to_pose(location_xyz: tuple[float, float, float],
                            rotation_pyr_deg: tuple[float, float, float]) -> np.ndarray:
    """
    Right-handed 4x4 pose from a CARLA transform.

    Args:
        location_xyz:     CARLA (x, y, z), metres.
        rotation_pyr_deg: CARLA (pitch, yaw, roll), degrees.

    Returns:
        T: [4, 4], maps body-frame points into the right-handed parent frame.
    """
    yaw, pitch, roll = carla_rotation_to_rh(*rotation_pyr_deg)
    pose = np.eye(4)
    pose[:3, :3] = ypr_to_matrix(yaw, pitch, roll)
    pose[:3, 3] = carla_vector_to_rh(*location_xyz)
    return pose
