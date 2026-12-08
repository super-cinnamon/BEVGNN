"""Tests for lean_pose.py (hand-computed values)."""
import numpy as np

from ptw_risk.generation.lean_pose import (lean_angle_rad, lean_to_carla_roll_deg, leaned_mount_position,
                                           level_camera_location_carla)


def test_lean_angle_45_degrees():
    assert np.isclose(lean_angle_rad(10.0, 0.981, 9.81), np.pi / 4)
    assert np.isclose(lean_angle_rad(10.0, -0.981, 9.81), -np.pi / 4)
    assert lean_angle_rad(0.0, 1.0, 9.81) == 0.0


def test_lateral_shift_is_height_times_sin():
    # Mount 1.5 m high, 30 deg lean left: y = 1.5 * sin 30 = 0.75, z = 1.5 * cos 30.
    leaned = leaned_mount_position(np.array([0.2, 0.0, 1.5]), np.deg2rad(30))
    assert np.allclose(leaned, [0.2, 0.75, 1.5 * np.cos(np.deg2rad(30))])


def test_level_camera_location_in_carla():
    # Ego at CARLA origin facing CARLA +x; a left lean moves the camera left = CARLA -y.
    loc = level_camera_location_carla(np.zeros(3), 0.0, np.array([0.0, 0.0, 2.0]), np.deg2rad(30))
    assert np.allclose(loc, [0.0, -1.0, 2.0 * np.cos(np.deg2rad(30))])
    assert np.isclose(lean_to_carla_roll_deg(np.deg2rad(10)), -10.0)
