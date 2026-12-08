"""Tests for spawn_geometry.py (ego-frame offsets -> CARLA world)."""
import numpy as np

from ptw_risk.generation.spawn_geometry import ego_offset_to_carla, ego_relative_yaw_to_carla, heading_velocity_carla


def test_left_offset_is_negative_carla_y():
    assert np.allclose(ego_offset_to_carla(np.zeros(3), 0.0, 0.0, 2.0), [0.0, -2.0, 0.0])


def test_offset_with_rotated_ego():
    # Ego at CARLA (10, 20, 1) facing CARLA +y (yaw 90). 5 m ahead -> (10, 25); 3 m left -> CARLA +x.
    assert np.allclose(ego_offset_to_carla(np.array([10.0, 20.0, 1.0]), 90.0, 5.0, 3.0), [13.0, 25.0, 1.0])


def test_relative_yaw():
    assert np.isclose(ego_relative_yaw_to_carla(0.0, np.pi / 2), -90.0)
    assert np.isclose(ego_relative_yaw_to_carla(90.0, np.pi / 2), 0.0)
    assert np.allclose(heading_velocity_carla(90.0, 2.0), [0.0, 2.0, 0.0])
