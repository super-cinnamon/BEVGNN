"""
box_codec.py

Converts between our box layout (common/records.py, ego frame) and the official
regression code of the Qwen-Drive detection head.

Ours     [Q, 10]: x, y, z (centre), w (across heading), l (along heading), h, sin, cos, vx, vy
Official [Q, 10]: cx, cy, log w_o, log l_o, cz (gravity centre), log h, sin, cos, vx, vy
  (heads.denormalize_bbox). Following mmdet3d LiDARInstance3DBoxes, the official w_o is the
  extent ALONG the heading and l_o the lateral one (geometry.box_corners docstring), i.e.
  w_o = our l, l_o = our w.
  # VERIFY (spec §22): check the w/l convention on a nuScenes sample (M4).

Inputs : box tensors in either layout
Outputs: box tensors in the other layout
Used by: losses.py, extract_queries.py
"""
from __future__ import annotations

import torch
from torch import Tensor

from ptw_risk.common.records import BOX_COS, BOX_H, BOX_L, BOX_SIN, BOX_VX, BOX_VY, BOX_W, BOX_X, BOX_Y, BOX_Z

# Indices of the official code (heads.denormalize_bbox).
OFF_CX, OFF_CY, OFF_LOG_W, OFF_LOG_L, OFF_CZ, OFF_LOG_H, OFF_SIN, OFF_COS, OFF_VX, OFF_VY = range(10)


def ours_to_official(boxes: Tensor, min_size_m: float = 1e-3) -> Tensor:
    """
    Encode our boxes as official regression targets.

    Args:
        boxes: [..., 10] our layout, ego frame, metres / m/s.
        min_size_m: floor applied before the log so degenerate sizes stay finite.

    Returns:
        [..., 10] official code.
    """
    out = torch.empty_like(boxes)
    out[..., OFF_CX] = boxes[..., BOX_X]
    out[..., OFF_CY] = boxes[..., BOX_Y]
    out[..., OFF_LOG_W] = boxes[..., BOX_L].clamp_min(min_size_m).log()  # official w = along heading
    out[..., OFF_LOG_L] = boxes[..., BOX_W].clamp_min(min_size_m).log()
    out[..., OFF_CZ] = boxes[..., BOX_Z]
    out[..., OFF_LOG_H] = boxes[..., BOX_H].clamp_min(min_size_m).log()
    out[..., OFF_SIN] = boxes[..., BOX_SIN]
    out[..., OFF_COS] = boxes[..., BOX_COS]
    out[..., OFF_VX] = boxes[..., BOX_VX]
    out[..., OFF_VY] = boxes[..., BOX_VY]
    return out


def official_to_ours(code: Tensor) -> Tensor:
    """
    Decode official regression outputs into our layout (sin / cos renormalised).

    Args:
        code: [..., 10] official code (metric centres, log sizes).

    Returns:
        [..., 10] our layout, ego frame.
    """
    out = torch.empty_like(code)
    out[..., BOX_X] = code[..., OFF_CX]
    out[..., BOX_Y] = code[..., OFF_CY]
    out[..., BOX_Z] = code[..., OFF_CZ]
    out[..., BOX_W] = code[..., OFF_LOG_L].exp()
    out[..., BOX_L] = code[..., OFF_LOG_W].exp()
    out[..., BOX_H] = code[..., OFF_LOG_H].exp()
    yaw = torch.atan2(code[..., OFF_SIN], code[..., OFF_COS])
    out[..., BOX_SIN] = torch.sin(yaw)
    out[..., BOX_COS] = torch.cos(yaw)
    out[..., BOX_VX] = code[..., OFF_VX]
    out[..., BOX_VY] = code[..., OFF_VY]
    return out
