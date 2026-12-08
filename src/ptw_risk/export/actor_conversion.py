"""
actor_conversion.py

Converts one raw actor record (CARLA left-handed, degrees) into a right-handed ActorState
in the global frame (spec §4), using only common/geometry/carla_frames.py.

The box centre is the actor location plus the bounding-box offset rotated by the actor
pose: because the mirror M = diag(1, -1, 1) satisfies R_rh = M R_lh M, the offset can be
converted first and rotated with the right-handed rotation.

Inputs : raw actor dict (common/raw_format.py RAW_ACTOR_KEYS)
Outputs: ActorState (metres, m/s, m/s^2, radians, global right-handed frame)
Used by: ext_tables/agent_state.py, ego_frame.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ptw_risk.common.geometry.carla_frames import (carla_angular_velocity_to_rh, carla_rotation_to_rh,
                                                   carla_vector_to_rh)
from ptw_risk.common.geometry.rotations import ypr_to_matrix


@dataclass
class ActorState:
    """One actor at one tick, right-handed global frame."""

    actor_id: int
    type_id: str
    role: str
    loc_m: np.ndarray          # [3] actor origin (CARLA actor location)
    center_m: np.ndarray       # [3] bounding-box centre
    yaw_rad: float
    pitch_rad: float
    roll_rad: float
    vel_mps: np.ndarray        # [3]
    acc_mps2: np.ndarray       # [3]
    yaw_rate_rps: float
    size_wlh_m: np.ndarray     # [3] (width, length, height)


def convert_actor(raw: dict[str, Any]) -> ActorState:
    """
    Convert a raw actor record to an ActorState.

    Args:
        raw: dict with keys id, type_id, role, loc, rot, vel, acc, ang_vel, extent, bbox_loc.

    Returns:
        ActorState in the right-handed global frame.
    """
    yaw, pitch, roll = carla_rotation_to_rh(*raw["rot"])
    loc_m = carla_vector_to_rh(*raw["loc"])
    offset_m = ypr_to_matrix(yaw, pitch, roll) @ carla_vector_to_rh(*raw["bbox_loc"])
    extent = np.asarray(raw["extent"], dtype=float)
    return ActorState(
        actor_id=int(raw["id"]), type_id=str(raw["type_id"]), role=str(raw["role"]),
        loc_m=loc_m, center_m=loc_m + offset_m,
        yaw_rad=float(yaw), pitch_rad=float(pitch), roll_rad=float(roll),
        vel_mps=carla_vector_to_rh(*raw["vel"]), acc_mps2=carla_vector_to_rh(*raw["acc"]),
        yaw_rate_rps=float(carla_angular_velocity_to_rh(*raw["ang_vel"])[2]),
        size_wlh_m=2.0 * np.array([extent[1], extent[0], extent[2]]),
    )


def find_actor(frame: dict[str, Any], actor_id: int) -> dict[str, Any] | None:
    """Raw actor record with `actor_id` in a frame, or None."""
    for actor in frame["actors"]:
        if int(actor["id"]) == actor_id:
            return actor
    return None
