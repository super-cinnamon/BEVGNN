"""Tests for kinematics.py (hand-computed derivatives)."""
import numpy as np
import pandas as pd

from ptw_risk.labels.kinematics import central_difference, fill_kinematics_from_positions, unwrap_yaw_rate
from tests.labels.helpers import agent_rows


def test_central_difference_quadratic():
    # x = t^2 sampled at 0, 1, 2: inside 2t exactly; ends one-sided: (1-0)/1 = 1, (4-1)/1 = 3.
    assert np.allclose(central_difference(np.array([0.0, 1.0, 4.0]), np.array([0.0, 1.0, 2.0])), [1, 2, 3])


def test_central_difference_vector_and_short():
    vals = np.array([[0.0, 0.0], [1.0, -2.0], [2.0, -4.0]])
    assert np.allclose(central_difference(vals, np.array([0.0, 0.5, 1.0])), [[2, -4]] * 3)
    assert np.allclose(central_difference(np.array([5.0]), np.array([0.0])), [0.0])


def test_yaw_rate_across_pi():
    yaw = np.array([np.pi - 0.1, -np.pi + 0.1])  # +0.2 rad across the wrap in 1 s
    assert np.allclose(unwrap_yaw_rate(yaw, np.array([0.0, 1.0])), [0.2, 0.2])


def test_pedestrian_velocity_from_positions():
    t = np.arange(4) * 0.1
    xy = np.stack([1.5 * t, np.zeros(4)], axis=1)
    ped = agent_rows("p", "pedestrian", t, xy, np.zeros((4, 2)))  # CARLA reports 0 velocity
    car = agent_rows("c", "car", t, xy, np.full((4, 2), 9.0))
    out = fill_kinematics_from_positions(pd.concat([ped, car]), ["pedestrian"])
    assert np.allclose(out[out.instance_token == "p"].vx_mps, 1.5)
    assert np.allclose(out[out.instance_token == "c"].vx_mps, 9.0)  # untouched
