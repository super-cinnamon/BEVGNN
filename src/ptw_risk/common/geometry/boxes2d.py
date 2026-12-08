"""
boxes2d.py

Axis-aligned 2D boxes [x1, y1, x2, y2] in pixels: IoU, 360-aware IoU across the
equirectangular seam, and the tight box of a binary mask.

Inputs : boxes [N, 4] (pixels), masks [H, W]
Outputs: IoU values / matrices, boxes
Used by: matching/iou360.py, export/visibility.py, tracking/ego_filter.py
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Areas [N] of boxes [N, 4]; inverted boxes have area 0."""
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def intersection_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Intersection areas [N, M] between boxes_a [N, 4] and boxes_b [M, 4]."""
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Pairwise IoU.

    Args:
        boxes_a: [N, 4], boxes_b: [M, 4], pixels.

    Returns:
        [N, M] IoU in [0, 1].
    """
    inter = intersection_matrix(boxes_a, boxes_b)
    union = box_area(boxes_a)[:, None] + box_area(boxes_b)[None, :] - inter
    return inter / (union + EPS)


def iou_360_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray, width_px: int) -> np.ndarray:
    """
    Pairwise IoU on an equirectangular panorama, allowing boxes to cross the seam.

    Boxes use the unwrapped convention (u1 in [0, W), u2 may exceed W). We compare box_b
    shifted by -W, 0 and +W and keep the best IoU (spec §12).

    Args:
        boxes_a: [N, 4], boxes_b: [M, 4], pixels.
        width_px: panorama width W.

    Returns:
        [N, M] IoU in [0, 1].
    """
    best = np.zeros((len(boxes_a), len(boxes_b)))
    for shift in (-width_px, 0, width_px):
        shifted = boxes_b + np.array([shift, 0, shift, 0], dtype=float)
        best = np.maximum(best, iou_matrix(boxes_a, shifted))
    return best


def box_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """
    Tight box of the True pixels of a mask, in continuous pixel coordinates.

    Args:
        mask: [H, W] bool.

    Returns:
        [4] (x1, y1, x2, y2) with x2 = last column + 1, or None if the mask is empty.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], dtype=float)
