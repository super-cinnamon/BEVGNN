"""
frames.py

Rigid transforms between the global, ego and sensor frames (spec §4).

- Global frame: right-handed version of the CARLA world frame.
- Ego frame: origin on the ground below the 360 rig, x forward, y left, z up, level.
- Body frame of a camera: x forward, y left, z up (same axes as ego).
- Optical (sensor) frame: x right, y down, z forward (OpenCV).

Inputs : 4x4 poses, points [N, 3]
Outputs: transformed points, composed / inverted poses
Used by: formats/, matching/, export/, perception/camera_models.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.rotations import rot_z, ypr_to_matrix

# Rotation that maps body-frame vectors (x fwd, y left, z up) to optical-frame vectors
# (x right, y down, z fwd): optical_x = -body_y, optical_y = -body_z, optical_z = body_x.
R_OPTICAL_FROM_BODY = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def make_pose(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """
    Build a 4x4 homogeneous pose.

    Args:
        rot:   [3, 3] rotation (child -> parent).
        trans: [3] child origin in the parent frame, metres.

    Returns:
        T: [4, 4].
    """
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = trans
    return pose


def invert_pose(pose: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 pose (uses R^T rather than a general inverse)."""
    rot_t = pose[:3, :3].T
    return make_pose(rot_t, -rot_t @ pose[:3, 3])


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Apply a 4x4 pose to points.

    Args:
        pose:   [4, 4] child -> parent.
        points: [N, 3] in the child frame.

    Returns:
        [N, 3] in the parent frame.
    """
    return points @ pose[:3, :3].T + pose[:3, 3]


def rotate_vectors(pose: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate direction or velocity vectors [N, 3] (translation ignored)."""
    return vectors @ pose[:3, :3].T


def level_ego_pose(x_m: float, y_m: float, z_m: float, yaw_rad: float) -> np.ndarray:
    """
    Pose of the level ego frame in the global frame (yaw only, no pitch or roll; spec §4).

    Args:
        x_m, y_m, z_m: ground point below the 360 rig, global frame, metres.
        yaw_rad:       ego heading, global frame, radians.

    Returns:
        T_global_from_ego: [4, 4].
    """
    return make_pose(rot_z(yaw_rad), np.array([x_m, y_m, z_m]))


def global_to_ego(pose_global_from_ego: np.ndarray, points_global: np.ndarray) -> np.ndarray:
    """
    Express global points in the ego frame.

    Args:
        pose_global_from_ego: [4, 4].
        points_global:        [N, 3], metres.

    Returns:
        [N, 3] ego-frame points, metres.
    """
    return transform_points(invert_pose(pose_global_from_ego), points_global)


def ego_to_global(pose_global_from_ego: np.ndarray, points_ego: np.ndarray) -> np.ndarray:
    """Inverse of `global_to_ego`: ego-frame points [N, 3] to global [N, 3]."""
    return transform_points(pose_global_from_ego, points_ego)


def camera_pose_in_ego(xyz_m: tuple[float, float, float], yaw_rad: float, pitch_rad: float,
                       roll_rad: float = 0.0) -> np.ndarray:
    """
    Pose of a camera *body* frame (x fwd, y left, z up) in the ego frame.

    Args:
        xyz_m: camera centre in the ego frame, metres.
        yaw_rad, pitch_rad, roll_rad: camera orientation, right-handed, radians.

    Returns:
        T_ego_from_cambody: [4, 4].
    """
    return make_pose(ypr_to_matrix(yaw_rad, pitch_rad, roll_rad), np.asarray(xyz_m, dtype=float))


def ego_to_optical(pose_ego_from_cambody: np.ndarray, points_ego: np.ndarray) -> np.ndarray:
    """
    Express ego-frame points in a pinhole camera's optical frame (x right, y down, z fwd).

    Args:
        pose_ego_from_cambody: [4, 4] from `camera_pose_in_ego`.
        points_ego:            [N, 3], metres.

    Returns:
        [N, 3] optical-frame points, metres.
    """
    points_body = transform_points(invert_pose(pose_ego_from_cambody), points_ego)
    return points_body @ R_OPTICAL_FROM_BODY.T


def optical_to_ego(pose_ego_from_cambody: np.ndarray, points_optical: np.ndarray) -> np.ndarray:
    """Inverse of `ego_to_optical`: optical-frame points [N, 3] to ego-frame [N, 3]."""
    points_body = points_optical @ R_OPTICAL_FROM_BODY
    return transform_points(pose_ego_from_cambody, points_body)
