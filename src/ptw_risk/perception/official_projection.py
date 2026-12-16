"""
official_projection.py

Routes every calibration use of the official Qwen-Drive perception code through
camera_models.py, so spherical (equirect) views work with the same weights (spec §10.2).

Projection call sites in the official code (external/Qwen-Drive-1.0, v1.0, read in full):
  1. view_transform.Uni3DVoxelPoolDepth.coord_preparing(img_metas)
       depth lift: inverse of lidar2img applied to the (u, v, d) frustum, then lidar2ego,
       then voxelisation into the [200, 200, 16] UVTR volume.
  2. bev_encoder.BEVFormerEncoder.point_sampling(reference_points, pc_range, img_metas)
       BEV cross-attention: lidar2img @ inv(lidar2ego) applied to ego reference points.
  3. geometry.project_to_image / build_lidar2img: visualisation only (not routed).
Both 1 and 2 assume a 4x4 pinhole matrix. Our replacements read
`img_metas[b]["ptw_cameras"]` (list of CameraModel, one per view, ego frame = their
"lidar" frame) and reproduce the official output shapes exactly.

Inputs : official model instance, img_metas carrying CameraModel lists
Outputs: the official (voxel_coords, mask) and (reference_points_cam, bev_mask) tensors
Used by: load_model.py (install_projection_routing), train_stage1.py
"""
from __future__ import annotations

import types
from typing import Any

import torch
from torch import Tensor, nn

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.camera_models import CameraModel, project, unproject
from ptw_risk.perception.config_schema import DepthConfig, QwenDriveConfig
from ptw_risk.perception.depth_bins import frustum_grid
from ptw_risk.perception.module_paths import get_module

log = get_logger(__name__)

CAMERAS_KEY = "ptw_cameras"


def cameras_of(img_metas: list[dict]) -> list[list[CameraModel]]:
    """CameraModel lists per batch element, from `img_metas[b]["ptw_cameras"]`."""
    return [meta[CAMERAS_KEY] for meta in img_metas]


def denormalise_reference_points(reference_points: Tensor, pc_range: list[float]) -> Tensor:
    """
    Official normalised reference points in [0, 1]^3 -> ego metres (same affine map).

    Args:
        reference_points: [B, D, Q, 3] normalised.
        pc_range: [x_min, y_min, z_min, x_max, y_max, z_max] metres.

    Returns:
        [B, D, Q, 3] metres, ego frame.
    """
    low = reference_points.new_tensor(pc_range[:3])
    high = reference_points.new_tensor(pc_range[3:])
    return reference_points * (high - low) + low


def routed_point_sampling(reference_points: Tensor, pc_range: list[float], img_metas: list[dict],
                          eps_m: float) -> tuple[Tensor, Tensor]:
    """
    Replacement for BEVFormerEncoder.point_sampling, through camera_models.project.

    Args:
        reference_points: [B, D, Q, 3] normalised pillar points (official layout).
        pc_range: detection range, metres.
        img_metas: per batch element, with "ptw_cameras".
        eps_m: minimum depth / range.

    Returns:
        reference_points_cam: [N_cam, B, Q, D, 2], (u / W, v / H) in [0, 1].
        bev_mask:             [N_cam, B, Q, D] bool.
    """
    points = denormalise_reference_points(reference_points.float(), pc_range)  # [B, D, Q, 3]
    per_batch_uv, per_batch_mask = [], []
    for b, cameras in enumerate(cameras_of(img_metas)):
        uv_cams, mask_cams = [], []
        for camera in cameras:
            u, v, _, valid = project(points[b], camera, eps_m)  # each [D, Q]
            uv = torch.stack([u / camera.width_px, v / camera.height_px], dim=-1)
            uv_cams.append(uv.permute(1, 0, 2))  # [Q, D, 2]
            mask_cams.append(valid.permute(1, 0))  # [Q, D]
        per_batch_uv.append(torch.stack(uv_cams))
        per_batch_mask.append(torch.stack(mask_cams))
    return torch.stack(per_batch_uv, dim=1), torch.stack(per_batch_mask, dim=1)


def lift_frustum_to_ego(camera: CameraModel, cfg: DepthConfig,
                        device: torch.device | str | None = None) -> Tensor:
    """
    Ego-frame points of a view's frustum grid.

    Returns:
        [W_f, H_f, D, 3] metres, ego frame.
    """
    grid = frustum_grid(camera.width_px, camera.height_px, cfg, device)
    return unproject(grid[..., 0], grid[..., 1], grid[..., 2], camera)


def voxelise(points_ego: Tensor, pc_range: list[float], voxel_size: list[float],
             voxel_shape: list[int]) -> tuple[Tensor, Tensor]:
    """
    Integer voxel indices of ego points, as in the official coord_preparing.

    Args:
        points_ego: [..., 3] metres.
        pc_range, voxel_size, voxel_shape: the module's UVTR volume definition.

    Returns:
        coords: [..., 3] int32 (x, y, z indices); inside: [...] bool.
    """
    low = points_ego.new_tensor(pc_range[:3])
    coords = ((points_ego - low) / points_ego.new_tensor(voxel_size)).int()
    inside = torch.ones(coords.shape[:-1], dtype=torch.bool, device=coords.device)
    for axis in range(3):
        inside &= (coords[..., axis] >= 0) & (coords[..., axis] < voxel_shape[axis])
    return coords, inside


def module_device(module: Any) -> torch.device:
    """Device of a module's first parameter (CPU for a parameter-less stand-in)."""
    params = module.parameters() if isinstance(module, nn.Module) else iter(())
    first = next(params, None)
    return first.device if first is not None else torch.device("cpu")


def routed_coord_preparing(module: nn.Module, img_metas: list[dict], cfg: DepthConfig) -> tuple[Tensor, Tensor]:
    """
    Replacement for Uni3DVoxelPoolDepth.coord_preparing, through camera_models.unproject.

    Args:
        module:    the official view-transform module (pc_range, voxel_size, voxel_shape).
        img_metas: per batch element, with "ptw_cameras" (all views of one size).
        cfg:       depth config (bins and stride).

    Returns:
        voxel_coords: [B, N, 1, D, H_f, W_f, 4] int32, (batch, x, y, z) as in the official code.
        mask:         [B, N, 1, D, H_f, W_f] bool.
    """
    # On the module's device, like the official frustum: the CUDA voxel pool reads these
    # tensors' raw pointers, so CPU coordinates there are an illegal memory access.
    device = module_device(module)
    per_batch = []
    for b, cameras in enumerate(cameras_of(img_metas)):
        per_cam = [lift_frustum_to_ego(camera, cfg, device) for camera in cameras]  # each [W_f, H_f, D, 3]
        per_batch.append(torch.stack(per_cam))
    points = torch.stack(per_batch)  # [B, N, W_f, H_f, D, 3]
    coords, inside = voxelise(points, module.pc_range, module.voxel_size, module.voxel_shape)
    batch_ix = torch.arange(points.shape[0], dtype=coords.dtype, device=device).view(-1, 1, 1, 1, 1, 1).expand(*coords.shape[:-1], 1)
    coords = torch.cat([batch_ix, coords], dim=-1)
    # Official order after permute(0, 1, 2, 5, 4, 3, 6): [B, N, C, D, H, W, 4], C = 1 sweep.
    coords = coords.permute(0, 1, 4, 3, 2, 5).unsqueeze(2).contiguous()
    inside = inside.permute(0, 1, 4, 3, 2).unsqueeze(2).contiguous()
    return coords, inside


def install_projection_routing(model: nn.Module, cfg: QwenDriveConfig) -> None:
    """
    Bind the routed projections onto the official encoder and view-transform instances.

    Only the two instances are changed (bound methods), never the official classes or files.

    Args:
        model: QwenDrivePerception (or any module with the configured sub-module paths).
        cfg:   wrapper config (module paths, depth config).
    """
    encoder = get_module(model, cfg.encoder_module)
    view_trans = get_module(model, cfg.view_transform_module)
    eps_m = cfg.depth.eps_m

    def point_sampling(self: Any, reference_points: Tensor, pc_range: list[float], img_metas: list[dict]):
        return routed_point_sampling(reference_points, pc_range, img_metas, eps_m)

    def coord_preparing(self: Any, img_metas: list[dict]):
        return routed_coord_preparing(self, img_metas, cfg.depth)

    encoder.point_sampling = types.MethodType(point_sampling, encoder)
    view_trans.coord_preparing = types.MethodType(coord_preparing, view_trans)
    log.info("routed official projections through camera_models (%s, %s)", cfg.encoder_module, cfg.view_transform_module)
