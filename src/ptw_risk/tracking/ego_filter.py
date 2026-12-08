"""
ego_filter.py

Fallback safety filter for the ego (spec §11, §19.6): rule-based, logged at every firing so
that failures of the learned "self" recognition stay measurable.

- 2D rule: drop a detection whose box is covered more than `mask_overlap_max` (50%) by the
  ego mask (ego_vehicle or ego_rider pixels). Equirect boxes may cross the seam (x2 > W).
- 3D rule: drop a 3D detection whose centre lies within `ego_radius_m` (1.5 m) of the ego
  origin (horizontal distance, ego frame).

Inputs : boxes [N, 4] (pixels) or MOT DataFrames, ego mask [H, W], 3D centres [N, 2] (m, ego)
Outputs: overlap fractions, keep masks, filtered DataFrames
Used by: caching/ (optional post-filter of MOT rows and 3D queries), evaluation/ego_metrics.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.config_schema import EgoFilterConfig

log = get_logger(__name__)


def summed_area_table(mask: np.ndarray) -> np.ndarray:
    """
    Integral image with a zero first row / column.

    Args:
        mask: [H, W] bool or numeric.

    Returns:
        [H + 1, W + 1] int64; sum of mask[r0:r1, c0:c1] = S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0].
    """
    table = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    table[1:, 1:] = np.asarray(mask, dtype=np.int64).cumsum(0).cumsum(1)
    return table


def rect_sum(table: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> int:
    """Sum of the mask over rows [r0, r1) and columns [c0, c1) (empty ranges give 0)."""
    if r1 <= r0 or c1 <= c0:
        return 0
    return int(table[r1, c1] - table[r0, c1] - table[r1, c0] + table[r0, c0])


def box_mask_pixels(table: np.ndarray, box: np.ndarray, width_px: int) -> tuple[int, int]:
    """
    Ego pixels and total pixels inside one box, splitting it at the seam when x2 > W.

    Args:
        table: summed-area table of the ego mask.
        box:   [4] (x1, y1, x2, y2), pixels, unwrapped convention.
        width_px: image width W.

    Returns:
        (ego_pixels, box_pixels).
    """
    height_px = table.shape[0] - 1
    r0, r1 = max(int(np.floor(box[1])), 0), min(int(np.ceil(box[3])), height_px)
    c0, c1 = int(np.floor(box[0])), int(np.ceil(box[2]))
    spans = [(max(c0, 0), min(c1, width_px))]
    if c1 > width_px:  # part of the box re-enters on the left of the panorama
        spans.append((0, min(c1 - width_px, width_px)))
    ego = sum(rect_sum(table, r0, r1, a, b) for a, b in spans)
    total = sum(max(b - a, 0) for a, b in spans) * max(r1 - r0, 0)
    return ego, total


def ego_overlap_fraction(boxes_xyxy: np.ndarray, ego_mask: np.ndarray) -> np.ndarray:
    """
    Fraction of each box's area covered by ego pixels.

    Args:
        boxes_xyxy: [N, 4] pixels (x2 may exceed W on panoramas).
        ego_mask:   [H, W] bool (or ego-mask values, non-zero = ego).

    Returns:
        [N] fractions in [0, 1].
    """
    table = summed_area_table(np.asarray(ego_mask) > 0)
    fractions = np.zeros(len(boxes_xyxy))
    for i, box in enumerate(np.asarray(boxes_xyxy, dtype=float)):
        ego, total = box_mask_pixels(table, box, ego_mask.shape[1])
        fractions[i] = ego / total if total > 0 else 0.0
    return fractions


def keep_by_ego_mask(boxes_xyxy: np.ndarray, ego_mask: np.ndarray, cfg: EgoFilterConfig, where: str) -> np.ndarray:
    """
    2D rule: keep mask [N] (False = dropped as ego); logs every firing.

    Args:
        boxes_xyxy: [N, 4] pixels; ego_mask: [H, W]; cfg: thresholds; where: label for the log.
    """
    fractions = ego_overlap_fraction(boxes_xyxy, ego_mask)
    keep = fractions <= cfg.mask_overlap_max
    for index in np.flatnonzero(~keep):
        log.info("ego filter 2D fired at %s: box %d overlap %.2f", where, index, fractions[index])
    return keep


def filter_mot_frame(detections: pd.DataFrame, ego_mask: np.ndarray, cfg: EgoFilterConfig) -> pd.DataFrame:
    """
    Apply the 2D rule to the rows of one MOT frame (columns x, y, w, h).

    Returns:
        The kept rows.
    """
    if detections.empty:
        return detections
    boxes = np.stack([detections.x, detections.y, detections.x + detections.w, detections.y + detections.h], axis=1)
    where = f"frame {int(detections.frame.iloc[0])}" if "frame" in detections else "frame ?"
    return detections[keep_by_ego_mask(boxes, ego_mask, cfg, where)]


def keep_by_ego_radius(centres_xy_ego: np.ndarray, cfg: EgoFilterConfig, where: str) -> np.ndarray:
    """
    3D rule: keep mask [N]; False where the horizontal distance to the ego origin is below
    `ego_radius_m`. Logs every firing.

    Args:
        centres_xy_ego: [N, 2] metres, ego frame.
    """
    dist_m = np.linalg.norm(np.asarray(centres_xy_ego, dtype=float).reshape(-1, 2), axis=1)
    keep = dist_m >= cfg.ego_radius_m
    for index in np.flatnonzero(~keep):
        log.info("ego filter 3D fired at %s: detection %d at %.2f m", where, index, dist_m[index])
    return keep
