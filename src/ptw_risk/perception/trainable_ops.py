"""
trainable_ops.py

Autograd for the two custom CUDA ops of the official Qwen-Drive release, which ships them
forward-only (inference): the depth voxel pool (view transform) and bf16 multi-scale
deformable attention (BEV encoder / decoder). Their C++ extensions already export backward
kernels (voxel_pool_depth_backward_all, ms_deform_attn backward); only the Python
torch.autograd.Function wrappers were missing, so Stage 1 training failed (voxel pool) or
would silently drop gradients (deformable attention returns a tensor with no grad_fn).

`install_trainable_ops` rebinds `qwen_drive_perception.ops.voxel_pool_depth` and
`.ms_deform_attn_bf16_forward`; the official callers import them from the module at call
time, so the official files stay unchanged. Forward results are identical to the originals.

Inputs : official op arguments
Outputs: same outputs, with gradients to img_feats / img_depth and to value / sampling
         locations / attention weights
Used by: perception/load_model.py
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd import Function

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


class VoxelPoolDepth(Function):
    """Official _VoxelPoolDepthCuda forward, plus voxel_pool_depth_backward_all."""

    @staticmethod
    def forward(ctx, img_feats, img_depth, coords, point_indices, ranks, B, N_sweep, N_cam, X, Y, Z, D, H, W):
        from qwen_drive_perception import ops

        out = ops._VoxelPoolDepthCuda.forward(ctx, img_feats, img_depth, coords, point_indices, ranks,
                                              B, N_sweep, N_cam, X, Y, Z, D, H, W)
        ctx.save_for_backward(img_feats, img_depth, coords.int().contiguous(), point_indices.int().contiguous())
        ctx.dims = (B, N_sweep, N_cam, X, Y, Z, D, H, W)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from qwen_drive_perception import ops

        img_feats, img_depth, coords, point_indices = ctx.saved_tensors
        grad_feats, grad_depth = ops._load_voxel_pool().voxel_pool_depth_backward_all(
            grad_out.contiguous(), img_feats, img_depth, coords, point_indices, *ctx.dims)
        return (grad_feats.to(img_feats.dtype), grad_depth.to(img_depth.dtype),
                None, None, None, None, None, None, None, None, None, None, None, None)


def voxel_pool_depth(img_feats: Tensor, img_depth: Tensor, voxel_coords: Tensor, mask: Tensor,
                     B: int, X: int, Y: int, Z: int) -> Tensor:
    """Drop-in for qwen_drive_perception.ops.voxel_pool_depth (same checks and indexing), differentiable."""
    assert img_feats.dim() == 5 and img_depth.dim() == 4 and voxel_coords.dim() == 7
    assert mask.shape == voxel_coords.shape[:-1]
    img_feats, img_depth = img_feats.contiguous(), img_depth.contiguous()
    voxel_coords, mask = voxel_coords.contiguous(), mask.contiguous()
    _, n_images, _, H, W = img_feats.shape
    _, N_sweep, N_cam, D, H_coords, W_coords = mask.shape
    assert H == H_coords and W == W_coords
    assert n_images == N_sweep * N_cam
    assert img_depth.shape[0] == B * N_sweep * N_cam and img_depth.shape[1:] == (D, H, W)
    flat_mask = mask.reshape(-1)
    point_indices = torch.arange(B * N_sweep * N_cam * D * H * W, device=mask.device, dtype=torch.int32)[flat_mask]
    coords = voxel_coords.reshape(-1, 4)[flat_mask].int()
    camera_indices = (point_indices // (D * H * W)) % N_cam
    ranks = (coords[:, 0] * N_cam * X * Y * Z + camera_indices * X * Y * Z
             + coords[:, 1] * Y * Z + coords[:, 2] * Z + coords[:, 3])
    return VoxelPoolDepth.apply(img_feats, img_depth, coords, point_indices, ranks, B, N_sweep, N_cam, X, Y, Z, D, H, W)


class MSDeformAttnBf16(Function):
    """bf16 multi-scale deformable attention with the extension's backward."""

    @staticmethod
    def forward(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        from qwen_drive_perception import ops

        ext = ops._load_ms_deform_attn_bf16()
        ctx.im2col_step = int(im2col_step)
        ctx.save_for_backward(value, spatial_shapes, level_start_index, sampling_locations, attention_weights)
        return ext.forward(value, spatial_shapes, level_start_index, sampling_locations, attention_weights,
                           ctx.im2col_step)

    @staticmethod
    def backward(ctx, grad_out):
        from qwen_drive_perception import ops

        value, shapes, start, loc, weights = ctx.saved_tensors
        grad_value, grad_loc, grad_weights = ops._load_ms_deform_attn_bf16().backward(
            value, shapes, start, loc, weights, grad_out.to(torch.bfloat16).contiguous(), ctx.im2col_step)
        return (grad_value.view(value.shape).to(value.dtype), None, None,
                grad_loc.view(loc.shape).to(loc.dtype), grad_weights.view(weights.shape).to(weights.dtype), None)


def ms_deform_attn_bf16_forward(value, spatial_shapes, level_start_index, sampling_locations, attention_weights,
                                im2col_step):
    """Drop-in for qwen_drive_perception.ops.ms_deform_attn_bf16_forward, differentiable."""
    return MSDeformAttnBf16.apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights,
                                  im2col_step)


def install_trainable_ops() -> None:
    """Rebind the official ops module's two entry points to the differentiable versions (idempotent)."""
    from qwen_drive_perception import ops

    ops.voxel_pool_depth = voxel_pool_depth
    ops.ms_deform_attn_bf16_forward = ms_deform_attn_bf16_forward
    log.info("installed differentiable voxel_pool_depth and ms_deform_attn_bf16")
