"""camera_models.py must agree with common/geometry (spec §21: spherical projection unit-tested)."""
import numpy as np
import torch

from ptw_risk.common.geometry.equirect import project_points_equirect
from ptw_risk.common.geometry.frames import ego_to_optical, invert_pose, transform_points
from ptw_risk.common.geometry.pinhole import project_points_pinhole
from ptw_risk.perception.camera_models import camera_from_view, lidar2img_matrix, project, unproject
from tests.perception.helpers import FakeView, toy_rng_points

RIG = (0.3, 0.0, 1.4)


def test_pinhole_matches_common_geometry():
    view = FakeView("pinhole", 0.4, 0.05, np.deg2rad(70), 896, 512)
    cam = camera_from_view(view, RIG)
    pts = toy_rng_points(200)
    u, v, depth, valid = project(pts, cam)
    pose = view.pose_ego_from_cambody(RIG)
    uv_ref, depth_ref, front = project_points_pinhole(view.intrinsics(), ego_to_optical(pose, pts.numpy().astype(float)))
    keep = front
    assert np.allclose(u.numpy()[keep], uv_ref[keep, 0], atol=1e-2)
    assert np.allclose(v.numpy()[keep], uv_ref[keep, 1], atol=1e-2)
    assert np.allclose(depth.numpy(), depth_ref, atol=1e-4)
    assert valid.any() and not (valid.numpy() & ~front).any()


def test_equirect_matches_common_geometry_and_depth_is_range():
    view = FakeView("equirect", 0.0, 0.0, 2 * np.pi, 2346, 1173)
    cam = camera_from_view(view, RIG)
    pts = toy_rng_points(200, seed=1)
    u, v, rng_m, valid = project(pts, cam)
    body = transform_points(invert_pose(view.pose_ego_from_cambody(RIG)), pts.numpy().astype(float))
    uv_ref, rng_ref = project_points_equirect(body, 2346, 1173)
    assert valid.all()
    assert np.allclose(u.numpy(), uv_ref[:, 0], atol=1e-2) and np.allclose(v.numpy(), uv_ref[:, 1], atol=1e-2)
    assert np.allclose(rng_m.numpy(), rng_ref, atol=1e-4)


def test_equirect_forward_and_left_pixels():
    view = FakeView("equirect", 0.0, 0.0, 2 * np.pi, 2000, 1000)
    cam = camera_from_view(view, (0.0, 0.0, 0.0))
    u, v, rng_m, _ = project(torch.tensor([[10.0, 0.0, 0.0], [0.0, 5.0, 0.0]]), cam)
    assert torch.allclose(u, torch.tensor([1000.0, 500.0])) and torch.allclose(v, torch.tensor([500.0, 500.0]))
    assert torch.allclose(rng_m, torch.tensor([10.0, 5.0]))


def test_unproject_round_trip_both_models():
    pts = toy_rng_points(50, seed=2)
    for view in (FakeView("pinhole", -1.0, 0.0, np.deg2rad(90), 830, 830),
                 FakeView("equirect", 0.0, 0.0, 2 * np.pi, 2346, 1173)):
        cam = camera_from_view(view, RIG)
        u, v, depth, front = project(pts, cam)
        back = unproject(u, v, depth, cam)
        if view.camera_model == "pinhole":
            # Only points in front of the camera are invertible.
            pts_k, back_k = pts[depth > 0], back[depth > 0]
        else:
            pts_k, back_k = pts, back
        assert torch.allclose(back_k, pts_k, atol=1e-3)


def test_lidar2img_matrix_matches_project():
    view = FakeView("pinhole", 1.2, 0.0, np.deg2rad(70), 896, 512)
    cam = camera_from_view(view, RIG)
    pts = toy_rng_points(30, seed=3)
    proj = torch.cat([pts, torch.ones(len(pts), 1)], 1) @ lidar2img_matrix(cam).T
    u, v, depth, _ = project(pts, cam)
    ok = depth > 0.1
    assert torch.allclose(proj[ok, 0] / proj[ok, 2], u[ok], atol=1e-2)
    assert torch.allclose(proj[:, 2], depth, atol=1e-4)
