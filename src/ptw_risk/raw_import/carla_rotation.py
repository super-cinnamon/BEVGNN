"""
carla_rotation.py

Round trips between CARLA rotations (left-handed, degrees) and right-handed rotation
matrices, built on common/geometry/carla_frames.py. Used to express a box-centre offset
in the actor frame and a camera rotation relative to its rig, both in CARLA convention.

Inputs : CARLA (pitch, yaw, roll) degrees, CARLA vectors
Outputs: [3, 3] right-handed rotation matrices, CARLA rotations, CARLA vectors
Used by: nucarla_actors.py, nucarla_meta.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.carla_frames import carla_rotation_to_rh, carla_vector_to_rh
from ptw_risk.common.geometry.rotations import matrix_to_ypr, ypr_to_matrix


def carla_rotation_matrix_rh(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """[3, 3] right-handed rotation matrix of a CARLA rotation."""
    return ypr_to_matrix(*carla_rotation_to_rh(pitch_deg, yaw_deg, roll_deg))


def rh_matrix_to_carla_rotation(rot: np.ndarray) -> dict[str, float]:
    """
    CARLA rotation (degrees) of a right-handed rotation matrix; inverse of
    carla_rotation_matrix_rh (carla_rotation_to_rh negates yaw and pitch).

    Args:
        rot: [3, 3] right-handed rotation matrix.

    Returns:
        {"pitch", "yaw", "roll"} in degrees, CARLA convention.
    """
    yaw_rad, pitch_rad, roll_rad = matrix_to_ypr(rot)
    return {"pitch": float(-np.rad2deg(pitch_rad)), "yaw": float(-np.rad2deg(yaw_rad)),
            "roll": float(np.rad2deg(roll_rad))}


def world_offset_to_actor_frame(offset_world: list[float], rot_pyr_deg: list[float]) -> list[float]:
    """
    Express a world-frame offset in the actor frame, both in CARLA convention.

    The mirror y -> -y (carla_vector_to_rh) is its own inverse, so the offset is mirrored,
    rotated by the transposed right-handed actor rotation and mirrored back.

    Args:
        offset_world: [3] CARLA world offset, metres (e.g. box centre minus actor location).
        rot_pyr_deg:  [3] actor rotation (pitch, yaw, roll), degrees.

    Returns:
        [3] offset in the CARLA actor frame, metres.
    """
    rot = carla_rotation_matrix_rh(*rot_pyr_deg)
    offset_actor_rh = rot.T @ carla_vector_to_rh(*offset_world)
    return [float(v) for v in carla_vector_to_rh(*offset_actor_rh)]
