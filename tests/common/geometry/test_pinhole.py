"""Tests for pinhole.py and the ego <-> optical transforms (spec §21: pinhole round trip)."""
import numpy as np

from ptw_risk.common.geometry.frames import camera_pose_in_ego, ego_to_optical, optical_to_ego
from ptw_risk.common.geometry.pinhole import (intrinsics_from_fov, pixel_centre_grid, project_points_pinhole,
                                              unproject_pixels)


def test_intrinsics_90deg():
    K = intrinsics_from_fov(1000, 500, np.pi / 2)
    assert np.isclose(K[0, 0], 500.0) and np.isclose(K[0, 2], 500.0) and np.isclose(K[1, 2], 250.0)


def test_pixel_ray_pixel_round_trip():
    K = intrinsics_from_fov(64, 48, np.deg2rad(70))
    uv = pixel_centre_grid(64, 48)
    rays = unproject_pixels(K, uv)
    uv_back, depth, valid = project_points_pinhole(K, rays * 7.0)
    assert valid.all() and np.allclose(uv_back, uv)


def test_point_ahead_projects_to_centre_and_left_point_to_left_half():
    K = intrinsics_from_fov(100, 100, np.pi / 2)
    pose = camera_pose_in_ego((0, 0, 1.5), 0.0, 0.0)
    pts_opt = ego_to_optical(pose, np.array([[10.0, 0.0, 1.5], [10.0, 5.0, 1.5]]))
    uv, depth, _ = project_points_pinhole(K, pts_opt)
    assert np.allclose(uv[0], [50, 50]) and np.isclose(depth[0], 10.0)
    assert uv[1, 0] < 50  # left in the world -> smaller u
    assert np.allclose(optical_to_ego(pose, pts_opt), [[10, 0, 1.5], [10, 5, 1.5]])


def test_point_behind_is_invalid():
    K = intrinsics_from_fov(100, 100, np.pi / 2)
    _, _, valid = project_points_pinhole(K, np.array([[0.0, 0.0, -1.0]]))
    assert not valid[0]
