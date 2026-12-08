"""
rotations.py

Rotation helpers in the right-handed convention of spec §4: yaw about +z (positive turns
x towards +y, i.e. to the left), pitch about +y, roll about +x, composed as
R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Quaternions are (w, x, y, z).

Inputs : angles in radians, 3x3 matrices, quaternions
Outputs: rotation matrices, angles, quaternions (NumPy, float64)
Used by: carla_frames.py, frames.py, boxes3d.py, formats/, graphs/
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def rot_x(angle_rad: float) -> np.ndarray:
    """Rotation matrix [3, 3] about +x by `angle_rad` (right-hand rule)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle_rad: float) -> np.ndarray:
    """Rotation matrix [3, 3] about +y by `angle_rad` (right-hand rule)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle_rad: float) -> np.ndarray:
    """Rotation matrix [3, 3] about +z by `angle_rad` (right-hand rule)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ypr_to_matrix(yaw_rad: float, pitch_rad: float, roll_rad: float) -> np.ndarray:
    """
    Rotation matrix from yaw, pitch, roll (intrinsic Z-Y'-X'').

    Args:
        yaw_rad, pitch_rad, roll_rad: angles in radians.

    Returns:
        R: [3, 3], maps body-frame vectors into the parent frame.
    """
    return rot_z(yaw_rad) @ rot_y(pitch_rad) @ rot_x(roll_rad)


def matrix_to_ypr(rot: np.ndarray) -> tuple[float, float, float]:
    """
    Inverse of `ypr_to_matrix` (pitch in [-pi/2, pi/2]).

    Args:
        rot: [3, 3] rotation matrix.

    Returns:
        (yaw_rad, pitch_rad, roll_rad).
    """
    pitch = float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0)))
    yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    roll = float(np.arctan2(rot[2, 1], rot[2, 2]))
    return yaw, pitch, roll


def rot2d(angle_rad: np.ndarray | float) -> np.ndarray:
    """
    2D rotation matrices.

    Args:
        angle_rad: scalar or [N] angles, radians.

    Returns:
        [2, 2] or [N, 2, 2] matrices rotating counter-clockwise by the angle.
    """
    angle = np.asarray(angle_rad, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def wrap_angle(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi


def matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
    """
    Quaternion (w, x, y, z) of a rotation matrix, with w >= 0.

    Uses Shepperd's method (stable for all rotations).

    Args:
        rot: [3, 3] rotation matrix.

    Returns:
        q: [4] unit quaternion.
    """
    m = rot
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q = q / (np.linalg.norm(q) + EPS)
    return q if q[0] >= 0 else -q


def quaternion_to_matrix(quat: np.ndarray) -> np.ndarray:
    """
    Rotation matrix of a quaternion (w, x, y, z); the quaternion is normalised first.

    Args:
        quat: [4] quaternion.

    Returns:
        R: [3, 3].
    """
    w, x, y, z = np.asarray(quat, dtype=float) / (np.linalg.norm(quat) + EPS)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_to_quaternion(yaw_rad: float) -> np.ndarray:
    """Quaternion (w, x, y, z) of a pure yaw rotation about +z."""
    return np.array([np.cos(yaw_rad / 2.0), 0.0, 0.0, np.sin(yaw_rad / 2.0)])
