"""
ego_frame.py

Ego frame and rig geometry (spec §4): the ego frame has its origin on the ground below
the 360 camera rig, x forward, y left, z up, and is level (yaw only).

The rig mount is stored in scene_meta.json in CARLA convention, relative to the ego actor.
VERIFY (spec §22): the ego actor location is assumed to lie on the ground (CARLA vehicle
origin at the bottom of the bounding box), so the rig height above ground = mount z.

Inputs : ego ActorState, raw mount dict {x, y, z, pitch, yaw, roll}
Outputs: 4x4 poses (global <- ego, ego <- rig body)
Used by: nuscenes_tables/ego_pose.py, calibrated_sensor.py, mot_tracks.py, bev_maps/
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ptw_risk.common.geometry.carla_frames import carla_rotation_to_rh, carla_vector_to_rh
from ptw_risk.common.geometry.frames import level_ego_pose, make_pose
from ptw_risk.common.geometry.rotations import rot_z, ypr_to_matrix
from ptw_risk.export.actor_conversion import ActorState


def mount_offset_rh(mount: dict[str, Any]) -> np.ndarray:
    """Rig mount position relative to the ego actor, right-handed, metres [3]."""
    return carla_vector_to_rh(mount["x"], mount["y"], mount["z"])


def mount_rotation_rh(mount: dict[str, Any]) -> np.ndarray:
    """Rig mount rotation relative to the ego actor, right-handed [3, 3]."""
    return ypr_to_matrix(*carla_rotation_to_rh(mount["pitch"], mount["yaw"], mount["roll"]))


def ego_pose_global(ego: ActorState, mount: dict[str, Any]) -> np.ndarray:
    """
    Level ego pose: ground point below the rig, heading of the ego actor.

    Args:
        ego:   ego ActorState (global frame).
        mount: raw mount dict.

    Returns:
        T_global_from_ego: [4, 4].
    """
    offset_xy = (rot_z(ego.yaw_rad) @ mount_offset_rh(mount))[:2]
    ground = ego.loc_m[:2] + offset_xy
    return level_ego_pose(ground[0], ground[1], float(ego.loc_m[2]), ego.yaw_rad)


def rig_pose_in_ego(mount: dict[str, Any]) -> np.ndarray:
    """
    Pose of the rig body frame (x fwd, y left, z up) in the ego frame: straight above the
    ego origin at the mount height, with the mount rotation (including mount jitter).

    Returns:
        T_ego_from_rig: [4, 4].
    """
    return make_pose(mount_rotation_rh(mount), np.array([0.0, 0.0, mount_offset_rh(mount)[2]]))
