"""Routed projections reproduce the official pinhole formulas and shapes."""
import types

import numpy as np
import torch
from torch import nn

from ptw_risk.perception.camera_models import camera_from_view, lidar2img_matrix
from ptw_risk.perception.config_schema import load_qwen_drive_config
from ptw_risk.perception.depth_bins import frustum_grid, num_bins
from ptw_risk.perception.official_projection import (CAMERAS_KEY, install_projection_routing,
                                                     routed_coord_preparing, routed_point_sampling)
from tests.perception.helpers import FakeView

PC_RANGE = [-51.2, -51.2, -5.0, 51.2, 51.2, 5.4]
RIG = (0.0, 0.0, 1.5)


def cameras():
    views = [FakeView("pinhole", yaw, 0.0, np.deg2rad(70), 96, 64) for yaw in (0.0, np.pi / 2)]
    return [camera_from_view(v, RIG) for v in views]


def official_point_sampling(reference_points, lidar2img, width, height):
    """Official BEVFormerEncoder.point_sampling math with lidar2ego = identity (pinhole)."""
    low, high = torch.tensor(PC_RANGE[:3]), torch.tensor(PC_RANGE[3:])
    pts = reference_points * (high - low) + low  # [B, D, Q, 3]
    pts_h = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    cam = torch.einsum("nij,bdqj->nbqdi", lidar2img, pts_h)
    eps = 1e-5
    mask = cam[..., 2] > eps
    uv = cam[..., :2] / torch.clamp(cam[..., 2:3], min=eps)
    uv = uv / torch.tensor([width, height])
    mask &= (uv[..., 0] > 0) & (uv[..., 0] < 1) & (uv[..., 1] > 0) & (uv[..., 1] < 1)
    return uv, mask


def test_point_sampling_matches_official_pinhole():
    cams = cameras()
    ref = torch.rand(1, 4, 50, 3)
    uv, mask = routed_point_sampling(ref, PC_RANGE, [{CAMERAS_KEY: cams}], 1e-5)
    assert uv.shape == (2, 1, 50, 4, 2) and mask.shape == (2, 1, 50, 4)
    uv_ref, mask_ref = official_point_sampling(ref, torch.stack([lidar2img_matrix(c) for c in cams]), 96, 64)
    agree = mask & mask_ref
    assert agree.sum() > 0 and torch.equal(mask, mask_ref)
    assert torch.allclose(uv[agree], uv_ref[agree], atol=1e-4)


def test_coord_preparing_shapes_and_official_pinhole_math():
    cfg = load_qwen_drive_config()
    module = types.SimpleNamespace(pc_range=PC_RANGE, voxel_size=[0.512, 0.512, 0.65], voxel_shape=[200, 200, 16])
    cams = cameras()
    coords, mask = routed_coord_preparing(module, [{CAMERAS_KEY: cams}], cfg.depth)
    d = num_bins(cfg.depth)
    assert coords.shape == (1, 2, 1, d, 4, 6, 4) and mask.shape == (1, 2, 1, d, 4, 6)
    # Official: frustum (u d, v d, d, 1) through inv(lidar2img) gives the ego point.
    grid = frustum_grid(96, 64, cfg.depth)  # [W_f, H_f, D, 3]
    w, h, k = 3, 2, 10
    u, v, depth = grid[w, h, k]
    point = torch.linalg.inv(lidar2img_matrix(cams[0])) @ torch.tensor([u * depth, v * depth, depth, 1.0])
    expected = ((point[:3] - torch.tensor(PC_RANGE[:3])) / torch.tensor(module.voxel_size)).int()
    assert torch.equal(coords[0, 0, 0, k, h, w, 1:], expected) and coords[0, 0, 0, k, h, w, 0] == 0


def test_equirect_lift_uses_range():
    cfg = load_qwen_drive_config()
    cam = camera_from_view(FakeView("equirect", 0.0, 0.0, 2 * np.pi, 128, 64), RIG)
    from ptw_risk.perception.official_projection import lift_frustum_to_ego

    pts = lift_frustum_to_ego(cam, cfg.depth)
    grid = frustum_grid(128, 64, cfg.depth)
    rng_m = (pts - torch.tensor(RIG)).norm(dim=-1)
    assert torch.allclose(rng_m, grid[..., 2], atol=1e-4)


def test_install_projection_routing_binds_instances():
    cfg = load_qwen_drive_config()
    root = nn.Module()
    root.bev_modeling = nn.Module()
    root.bev_modeling.view_trans = nn.Module()
    root.bev_modeling.head = nn.Module()
    root.bev_modeling.head.transformer = nn.Module()
    root.bev_modeling.head.transformer.encoder = nn.Module()
    install_projection_routing(root, cfg)
    uv, mask = root.bev_modeling.head.transformer.encoder.point_sampling(torch.rand(1, 2, 5, 3), PC_RANGE,
                                                                         [{CAMERAS_KEY: cameras()}])
    assert uv.shape == (2, 1, 5, 2, 2)
