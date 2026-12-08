"""
ego_metrics.py

Ego metrics (spec §17, §19.4):
- 2D ego false-positive rate: detections whose box is covered by the ego mask above a
  fraction (per frame);
- 3D ego false-positive rate: predicted centres within a radius of the ego origin;
- near-ego recall: ground-truth agents within a radius of the ego that are detected;
- confusion of ego_rider vs pedestrian vs other riders (crosstab of labels).

Inputs : 2D boxes [K, 4] (pixels) with ego masks [H, W]; DetectionSample list (ego frame)
Outputs: dicts of floats / DataFrames
Used by: evaluation/benchmark_report.py, tracking YOLO fine-tune report (M6)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.evaluation.config_schema import EgoMetricConfig
from ptw_risk.evaluation.detection import DetectionSample
from ptw_risk.evaluation.detection_by_direction import matched_gt_flags


def ego_coverage(boxes_xyxy: np.ndarray, ego_mask: np.ndarray) -> np.ndarray:
    """
    Fraction of each box's area covered by ego pixels.

    Args:
        boxes_xyxy: [K, 4] pixel boxes (clipped to the image).
        ego_mask:   [H, W] bool.

    Returns:
        [K] in [0, 1].
    """
    integral = np.pad(ego_mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = ego_mask.shape
    x1, x2 = (np.clip(np.round(boxes_xyxy[:, c]), 0, width).astype(int) for c in (0, 2))
    y1, y2 = (np.clip(np.round(boxes_xyxy[:, c]), 0, height).astype(int) for c in (1, 3))
    inside = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    area = np.maximum((x2 - x1) * (y2 - y1), 1)
    return inside / area


def ego_fp_rate_2d(frames: list[tuple[np.ndarray, np.ndarray]], cfg: EgoMetricConfig) -> dict[str, float]:
    """
    2D ego false positives.

    Args:
        frames: list of (boxes [K, 4], ego mask [H, W] bool), one per frame.

    Returns:
        {"ego_fp_per_frame", "frames_with_ego_fp"} (the latter a fraction of frames).
    """
    counts = np.array([(ego_coverage(b, m) > cfg.mask_overlap_frac).sum() for b, m in frames], dtype=float)
    if len(counts) == 0:
        return {"ego_fp_per_frame": float("nan"), "frames_with_ego_fp": float("nan")}
    return {"ego_fp_per_frame": float(counts.mean()), "frames_with_ego_fp": float((counts > 0).mean())}


def ego_fp_rate_3d(samples: list[DetectionSample], cfg: EgoMetricConfig) -> dict[str, float]:
    """3D ego false positives: predicted centres within cfg.ego_radius_m of the ego origin."""
    counts = np.array([(np.linalg.norm(s.pred_xy, axis=1) < cfg.ego_radius_m).sum() for s in samples], dtype=float)
    if len(counts) == 0:
        return {"ego_fp3d_per_frame": float("nan"), "frames_with_ego_fp3d": float("nan")}
    return {"ego_fp3d_per_frame": float(counts.mean()), "frames_with_ego_fp3d": float((counts > 0).mean())}


def near_ego_recall(samples: list[DetectionSample], cfg: EgoMetricConfig) -> float:
    """Recall of ground-truth agents within cfg.near_ego_radius_m of the ego (NaN if none)."""
    n_gt, n_hit = 0, 0
    for sample in samples:
        near = np.linalg.norm(sample.gt_xy, axis=1) < cfg.near_ego_radius_m
        n_gt += int(near.sum())
        n_hit += int(matched_gt_flags(sample, cfg.match_dist_m)[near].sum())
    return n_hit / n_gt if n_gt else float("nan")


def ego_confusion(true_labels: list[str], predicted_labels: list[str]) -> pd.DataFrame:
    """Confusion table (rows true, columns predicted), e.g. ego_rider / pedestrian / rider."""
    return pd.crosstab(pd.Series(true_labels, name="true"), pd.Series(predicted_labels, name="predicted"))
