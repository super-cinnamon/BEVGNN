"""
iou360.py

IoU between 2D boxes on the equirectangular panorama, allowing the seam: best of
shifts -W, 0, +W (spec §12). Also converts MOT (x, y, w, h) rows to (x1, y1, x2, y2).

Inputs : boxes [N, 4] / [M, 4] in pixels (unwrapped convention), panorama width
Outputs: IoU matrix [N, M]
Used by: query_track_match.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.boxes2d import iou_360_matrix


def iou360(boxes_a: np.ndarray, boxes_b: np.ndarray, width_px: int) -> np.ndarray:
    """
    Seam-aware IoU matrix.

    Args:
        boxes_a: [N, 4], boxes_b: [M, 4], (x1, y1, x2, y2) pixels; x2 may exceed W.
        width_px: panorama width W.

    Returns:
        [N, M] IoU in [0, 1].
    """
    return iou_360_matrix(np.asarray(boxes_a, float).reshape(-1, 4), np.asarray(boxes_b, float).reshape(-1, 4), width_px)


def mot_to_xyxy(tracks: pd.DataFrame) -> np.ndarray:
    """
    Convert MOT rows to corner boxes.

    Args:
        tracks: DataFrame with columns x, y, w, h (pixels).

    Returns:
        [K, 4] (x1, y1, x2, y2), pixels.
    """
    x1, y1 = tracks["x"].to_numpy(float), tracks["y"].to_numpy(float)
    return np.stack([x1, y1, x1 + tracks["w"].to_numpy(float), y1 + tracks["h"].to_numpy(float)], axis=1)
