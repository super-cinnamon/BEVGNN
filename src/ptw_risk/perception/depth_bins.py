"""
depth_bins.py

Depth-bin definition of the depth lift, per camera model (spec §10.2). The official model
predicts a categorical distribution over bins [min_m, max_m) every step_m (FRUSTUM_RANGE /
FRUSTUM_SIZE: 1.0 .. 59.5 m, 118 bins). For pinhole views a bin value is a forward depth
(optical z); for equirect views the same values are read as straight-line ranges, so the
lifted point lies on a sphere around the camera instead of a plane.

Inputs : DepthConfig, camera model name, image size
Outputs: bin values [D] (metres), frustum grid [W_f, H_f, D, 3] (u px, v px, depth value)
Used by: official_projection.py
"""
from __future__ import annotations

import torch
from torch import Tensor

from ptw_risk.perception.config_schema import DepthConfig

DEPTH_MEANING = {"pinhole": "forward_depth", "equirect": "range"}


def depth_meaning(camera_kind: str) -> str:
    """What a depth-bin value means for a camera model ('forward_depth' or 'range')."""
    if camera_kind not in DEPTH_MEANING:
        raise ValueError(f"unknown camera model {camera_kind!r}")
    return DEPTH_MEANING[camera_kind]


def bin_values_m(cfg: DepthConfig, device: torch.device | str | None = None) -> Tensor:
    """
    Depth-bin values, metres, as in the official frustum (torch.arange semantics).

    Returns:
        [D] float32; with the default config D = 118 (1.0, 1.5, ..., 59.5).
    """
    return torch.arange(cfg.min_m, cfg.max_m, cfg.step_m, dtype=torch.float32, device=device)


def num_bins(cfg: DepthConfig) -> int:
    """Number of depth bins D (must equal the depth network's output channels)."""
    return int(bin_values_m(cfg).numel())


def frustum_grid(width_px: int, height_px: int, cfg: DepthConfig,
                 device: torch.device | str | None = None) -> Tensor:
    """
    The frustum grid of one view: one column per `pixel_stride` pixels, one slice per bin.

    Matches Uni3DVoxelPoolDepth.frustum for the official 896 x 512 input, but follows the
    view's own size so that larger views (e.g. the equirect panorama) line up with their
    ViT patch grid.

    Args:
        width_px, height_px: view size, pixels.
        cfg: depth config.
        device: where to build the grid (the view transform's device at inference).

    Returns:
        [W_f, H_f, D, 3] float32: (u px, v px, depth value m); u = 0, stride, 2 stride, ...
    """
    us = torch.arange(0.0, width_px, cfg.pixel_stride, dtype=torch.float32, device=device)
    vs = torch.arange(0.0, height_px, cfg.pixel_stride, dtype=torch.float32, device=device)
    grid = torch.meshgrid([us, vs, bin_values_m(cfg, device)], indexing="ij")
    return torch.stack(grid, dim=-1)
