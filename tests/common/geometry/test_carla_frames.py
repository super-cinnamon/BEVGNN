"""Tests for CARLA -> right-handed conversion (spec §21: known actor to the left)."""
import numpy as np

from ptw_risk.common.geometry.carla_frames import (carla_angular_velocity_to_rh, carla_rotation_to_rh,
                                                   carla_transform_to_pose, carla_vector_to_rh)
from ptw_risk.common.geometry.frames import global_to_ego, level_ego_pose


def test_actor_to_the_left_has_positive_y():
    # Ego at the origin facing +x. In CARLA an actor 3 m to the left has y = -3.
    actor_rh = carla_vector_to_rh(5.0, -3.0, 0.0)
    assert np.allclose(actor_rh, [5.0, 3.0, 0.0])


def test_carla_yaw_right_turn_becomes_negative_yaw():
    # CARLA yaw +90 deg points along CARLA +y (to the right); ours must point to -y.
    pose = carla_transform_to_pose((0, 0, 0), (0.0, 90.0, 0.0))
    forward = pose[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(forward, [0.0, -1.0, 0.0])


def test_actor_left_of_rotated_ego_in_ego_frame():
    # Ego at CARLA (10, 20) with CARLA yaw 90 (facing CARLA +y). An actor to its left sits at
    # CARLA (10 + 3, 20) (left of +y in a left-handed frame is +x). Expect ego y = +3.
    yaw, _, _ = carla_rotation_to_rh(0.0, 90.0, 0.0)
    ego_xyz = carla_vector_to_rh(10.0, 20.0, 0.0)
    ego_pose = level_ego_pose(ego_xyz[0], ego_xyz[1], 0.0, yaw)
    actor = carla_vector_to_rh(13.0, 20.0, 0.0)[None]
    assert np.allclose(global_to_ego(ego_pose, actor), [[0.0, 3.0, 0.0]])


def test_angular_velocity_mirror():
    assert np.allclose(carla_angular_velocity_to_rh(0.0, 0.0, 90.0), [0.0, 0.0, -np.pi / 2])
