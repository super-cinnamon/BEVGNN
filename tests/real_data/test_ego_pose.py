"""Tests for ego_pose.py (hand-computed values)."""
import dataclasses

import numpy as np
import pandas as pd

from ptw_risk.real_data.config_schema import load_real_data_config
from ptw_risk.real_data.ego_pose import EARTH_RADIUS_M, ego_pose_table, heading_with_hold, latlon_to_local_m


def test_local_metres():
    local = latlon_to_local_m(np.array([0.001, 0.0]), np.array([0.0, 0.001]), 0.0, 0.0)
    expected = np.deg2rad(0.001) * EARTH_RADIUS_M  # ~111.2 m
    assert np.allclose(local, [[0.0, expected], [expected, 0.0]])
    at_60 = latlon_to_local_m(np.array([60.0]), np.array([0.001]), 60.0, 0.0)
    assert np.isclose(at_60[0, 0], expected * 0.5)


def test_heading_hold():
    vel = np.array([[0.1, 0.0], [0.0, 5.0], [0.2, 0.0], [-5.0, 0.0]])
    assert np.allclose(heading_with_hold(vel, 1.0), [np.pi / 2, np.pi / 2, np.pi / 2, np.pi])


def test_ego_pose_straight_north():
    # 10 m/s due north for 2 s, GPS at 1 Hz.
    step = np.rad2deg(10.0 / EARTH_RADIUS_M)
    gps = pd.DataFrame({"t_s": [0.0, 1.0, 2.0], "lat_deg": [0.0, step, 2 * step], "lon_deg": [0.0] * 3,
                        "alt_m": [100.0, 100.0, 100.0]})
    cfg = dataclasses.replace(load_real_data_config(), min_speed_for_yaw_mps=1.0)
    poses = ego_pose_table(gps, np.arange(0.0, 2.01, 0.5), cfg)
    assert np.allclose(poses["y_m"], [0, 5, 10, 15, 20]) and np.allclose(poses["x_m"], 0, atol=1e-9)
    assert np.allclose(poses["speed_mps"], 10.0) and np.allclose(poses["yaw_rad"], np.pi / 2)
    assert np.allclose(poses["z_m"], 0.0) and np.allclose(poses["yaw_rate_rps"], 0.0)
