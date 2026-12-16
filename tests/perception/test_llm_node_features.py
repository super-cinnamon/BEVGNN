"""Tests for perception/llm_node_features.py (pooling language-model features under boxes)."""
import numpy as np
import torch

from ptw_risk.perception.camera_models import CameraModel
from ptw_risk.perception.llm_node_features import fixed_projection, pool_llm_features, token_cells


def equirect(width=360, height=180):
    return CameraModel(kind="equirect", ego_from_cambody=torch.eye(4), width_px=width, height_px=height, K=None)


def box(x, y, z=0.0):
    return np.array([x, y, z, 2.0, 4.0, 1.5, 0.0, 1.0, 0.0, 0.0])


def test_fixed_projection_is_deterministic():
    assert torch.equal(fixed_projection(16, 4, 0), fixed_projection(16, 4, 0))
    assert not torch.equal(fixed_projection(16, 4, 0), fixed_projection(16, 4, 1))


def test_boxes_in_different_directions_land_in_different_cells_and_pool_their_features():
    cam = equirect()
    boxes = np.stack([box(10.0, 0.0), box(0.0, 10.0), box(-10.0, 0.0)])
    cells, valid = token_cells(boxes, [cam], (4, 8))
    assert valid.all() and len({tuple(c) for c in cells.tolist()}) == 3
    grid = torch.zeros(1, 4, 8, 3)
    for k, (_, r, c) in enumerate(cells):
        grid[0, r, c, k] = 1.0
    out = pool_llm_features(boxes, [cam], grid, torch.eye(3), half_window=0)
    assert out.dtype == np.float16 and np.allclose(out, np.eye(3))
