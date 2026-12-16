"""
llm_node_features.py

Language-model features per detection (docs/llm_graph_ideas.md, option 1). The perception
head reads the language model's final hidden states at the image tokens, a grid of
[N_cam, h, w, C] for each frame (modeling_perception.py `infer`). This module pools that
grid under each detected box and compresses it to K numbers per box, so that graph nodes
can carry what the model "sees" at the object, beyond its box.

- The box centre (x, y, z) is projected into every view (camera_models.project). The first
  view where it is visible gives the token cell (u * w / W, v * h / H), and the features of
  a (2 * half + 1)^2 window of cells around it are averaged.
- The C-dim average is compressed by a fixed, seeded random projection to K dims
  (C x K Gaussian / sqrt(C)). The projection is not learned, so the cache stays small; the
  GNN learns on top of it.
- Boxes visible in no view get zeros.

The views are in the model's camera order, i.e. the order of Stage1Sample.views
(official_forward.py cam_order), which is also the order of the image tokens.

Inputs : boxes [Q, 10] (ego frame), view cameras, LLM token grid [N_cam, h, w, C]
Outputs: [Q, K] float16
Used by: perception/inference.py
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ptw_risk.common.records import BOX_X, BOX_Y, BOX_Z
from ptw_risk.perception.camera_models import CameraModel, project


def fixed_projection(in_dim: int, out_dim: int, seed: int) -> Tensor:
    """[in_dim, out_dim] seeded Gaussian projection scaled by 1/sqrt(in_dim) (float32, CPU)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(in_dim, out_dim, generator=generator) / in_dim ** 0.5


def token_cells(boxes: np.ndarray, cameras: list[CameraModel], grid_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Token cell of each box centre.

    Args:
        boxes:   [Q, 10] boxes, ego frame.
        cameras: one CameraModel per view, in token order.
        grid_hw: (h, w) of the token grid of one view.

    Returns:
        cells [Q, 3] long (view, row, col); valid [Q] bool (visible in some view).
    """
    h, w = grid_hw
    centres = torch.as_tensor(boxes[:, [BOX_X, BOX_Y, BOX_Z]], dtype=torch.float32)
    cells = np.zeros((len(boxes), 3), dtype=np.int64)
    valid = np.zeros(len(boxes), dtype=bool)
    for view, camera in enumerate(cameras):
        u, v, _, ok = project(centres, camera)
        take = ok.numpy() & ~valid
        if not take.any():
            continue
        cells[take, 0] = view
        cells[take, 1] = np.clip((v.numpy()[take] / camera.height_px * h).astype(np.int64), 0, h - 1)
        cells[take, 2] = np.clip((u.numpy()[take] / camera.width_px * w).astype(np.int64), 0, w - 1)
        valid |= take
    return cells, valid


def pool_llm_features(boxes: np.ndarray, cameras: list[CameraModel], grid: Tensor, projection: Tensor,
                      half_window: int = 1) -> np.ndarray:
    """
    Pooled and projected language-model features per box.

    Args:
        boxes:       [Q, 10] boxes, ego frame.
        cameras:     view cameras in token order.
        grid:        [N_cam, h, w, C] language-model hidden states at the image tokens.
        projection:  [C, K] (fixed_projection).
        half_window: pooling window half-size in cells (1 -> 3 x 3).

    Returns:
        [Q, K] float16 (zeros for boxes visible in no view).
    """
    n_cam, h, w, _ = grid.shape
    cells, valid = token_cells(boxes, cameras[:n_cam], (h, w))
    out = np.zeros((len(boxes), projection.shape[1]), dtype=np.float16)
    if not valid.any():
        return out
    # Window average via a box filter over each view's grid: [N_cam, h, w, C].
    channels_first = grid.float().permute(0, 3, 1, 2)
    k = 2 * half_window + 1
    pooled = torch.nn.functional.avg_pool2d(channels_first, k, stride=1, padding=half_window,
                                            count_include_pad=False).permute(0, 2, 3, 1)
    idx = torch.as_tensor(cells[valid], device=grid.device)
    picked = pooled[idx[:, 0], idx[:, 1], idx[:, 2]]  # [V, C]
    out[valid] = (picked @ projection.to(picked.device)).cpu().numpy().astype(np.float16)
    return out
