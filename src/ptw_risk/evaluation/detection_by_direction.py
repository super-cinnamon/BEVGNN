"""
detection_by_direction.py

Detection recall as a function of azimuth around the ego (spec §17), to expose seam and
corner effects of each format. Azimuth = atan2(y, x) of the ground-truth centre in the ego
frame (0 = forward, positive = left, spec §4), binned uniformly over [-pi, pi).

Inputs : DetectionSample list, DirectionConfig
Outputs: DataFrame with one row per azimuth bin
Used by: evaluation/benchmark_report.py, perception Stage 1 validation (spec §21 M5)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.evaluation.config_schema import DirectionConfig
from ptw_risk.evaluation.detection import DetectionSample, match_by_centre_distance


def matched_gt_flags(sample: DetectionSample, threshold_m: float) -> np.ndarray:
    """[G] bool: ground truth matched by a same-class prediction within the threshold."""
    matched = np.zeros(len(sample.gt_xy), dtype=bool)
    for cls in np.unique(sample.gt_class):
        gt_keep = sample.gt_class == cls
        pred_keep = sample.pred_class == cls
        _, gt_matched = match_by_centre_distance(sample.pred_xy[pred_keep], sample.pred_score[pred_keep],
                                                 sample.gt_xy[gt_keep], threshold_m)
        matched[np.flatnonzero(gt_keep)] = gt_matched
    return matched


def azimuth_bin(xy_m: np.ndarray, num_bins: int) -> np.ndarray:
    """[G] bin index of the azimuth of ego-frame points [G, 2]; bin 0 starts at -pi (behind, right side)."""
    azimuth = np.arctan2(xy_m[:, 1], xy_m[:, 0])
    return np.clip(((azimuth + np.pi) / (2 * np.pi) * num_bins).astype(int), 0, num_bins - 1)


def recall_by_direction(samples: list[DetectionSample], cfg: DirectionConfig) -> pd.DataFrame:
    """
    Recall per azimuth bin.

    Returns:
        DataFrame with columns bin_start_deg, bin_end_deg, n_gt, n_matched, recall (NaN if n_gt = 0).
    """
    n_gt = np.zeros(cfg.num_bins)
    n_matched = np.zeros(cfg.num_bins)
    for sample in samples:
        bins = azimuth_bin(sample.gt_xy, cfg.num_bins)
        np.add.at(n_gt, bins, 1)
        np.add.at(n_matched, bins, matched_gt_flags(sample, cfg.dist_threshold_m))
    edges = np.linspace(-180.0, 180.0, cfg.num_bins + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(n_gt > 0, n_matched / n_gt, np.nan)
    return pd.DataFrame({"bin_start_deg": edges[:-1], "bin_end_deg": edges[1:],
                         "n_gt": n_gt.astype(int), "n_matched": n_matched.astype(int), "recall": recall})
