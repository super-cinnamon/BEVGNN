"""Tests for rotations.py."""
import numpy as np

from ptw_risk.common.geometry.rotations import (matrix_to_quaternion, matrix_to_ypr, quaternion_to_matrix,
                                                rot2d, wrap_angle, yaw_to_quaternion, ypr_to_matrix)


def test_yaw_turns_x_to_the_left():
    assert np.allclose(ypr_to_matrix(np.pi / 2, 0, 0) @ [1, 0, 0], [0, 1, 0])


def test_ypr_round_trip():
    angles = (0.3, -0.2, 0.1)
    assert np.allclose(matrix_to_ypr(ypr_to_matrix(*angles)), angles)


def test_quaternion_round_trip():
    rot = ypr_to_matrix(2.5, 0.4, -1.0)
    assert np.allclose(quaternion_to_matrix(matrix_to_quaternion(rot)), rot)


def test_yaw_quaternion():
    assert np.allclose(quaternion_to_matrix(yaw_to_quaternion(0.7)), ypr_to_matrix(0.7, 0, 0))


def test_rot2d_and_wrap():
    assert np.allclose(rot2d(np.pi / 2) @ [1, 0], [0, 1])
    assert np.isclose(wrap_angle(3 * np.pi / 2), -np.pi / 2)
