"""
detection.py

nuScenes-style detection mAP with centre-distance matching on the ground plane (Caesar et
al., "nuScenes", CVPR 2020, §3.1; nuscenes-devkit detection/algo.py), per class and for the
motorcycle group separately (spec §17).

Matching: within each sample, predictions in decreasing score order each take the closest
unmatched ground truth of the same class within the distance threshold.
AP: precision is made monotone (max precision at recall >= r), sampled on a uniform
recall grid; points with recall <= min_recall are dropped, min_precision is subtracted
(clipped at 0) and the mean is rescaled by 1 / (1 - min_precision). The devkit interpolates
the raw precision instead of its envelope; the envelope gives the standard monotone curve.

Inputs : DetectionSample list (ego-frame centres, metres; class indices from categories.yaml)
Outputs: AP per (class, threshold), mAP; DataFrame
Used by: evaluation/detection_by_direction.py, evaluation/ego_metrics.py, perception Stage 1 validation
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptw_risk.evaluation.config_schema import DetectionMetricConfig


@dataclass
class DetectionSample:
    """
    Predictions and ground truth of one sample (ego excluded from ground truth, spec §19).

    pred_xy [P, 2] m, pred_score [P], pred_class [P] int; gt_xy [G, 2] m, gt_class [G] int.
    """

    sample_token: str
    pred_xy: np.ndarray
    pred_score: np.ndarray
    pred_class: np.ndarray
    gt_xy: np.ndarray
    gt_class: np.ndarray


def match_by_centre_distance(pred_xy: np.ndarray, pred_score: np.ndarray, gt_xy: np.ndarray,
                             threshold_m: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Greedy centre-distance matching of one sample (one class).

    Args:
        pred_xy: [P, 2], pred_score: [P], gt_xy: [G, 2]; metres, ego frame.
        threshold_m: maximum centre distance.

    Returns:
        is_tp:      [P] bool, in the input order.
        gt_matched: [G] bool.
    """
    is_tp = np.zeros(len(pred_xy), dtype=bool)
    gt_matched = np.zeros(len(gt_xy), dtype=bool)
    for p in np.argsort(-pred_score, kind="stable"):
        dist = np.linalg.norm(gt_xy - pred_xy[p], axis=1)
        dist[gt_matched] = np.inf
        if len(dist) and dist.min() <= threshold_m:
            best = int(np.argmin(dist))
            gt_matched[best], is_tp[p] = True, True
    return is_tp, gt_matched


def interpolated_ap(scores: np.ndarray, is_tp: np.ndarray, n_gt: int, cfg: DetectionMetricConfig) -> float:
    """
    nuScenes-style AP from pooled predictions (see module docstring). NaN when n_gt == 0.

    Args:
        scores: [P] scores of all predictions of the class.
        is_tp:  [P] bool.
        n_gt:   number of ground-truth objects of the class.
    """
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / n_gt
    grid = np.linspace(0.0, 1.0, cfg.recall_grid_points)
    envelope = np.array([precision[recall >= r].max() if (recall >= r).any() else 0.0 for r in grid])
    start = int(round(cfg.min_recall * (cfg.recall_grid_points - 1))) + 1 if cfg.min_recall > 0 else 0
    clipped = np.clip(envelope[start:] - cfg.min_precision, 0.0, None)
    return float(clipped.mean() / (1.0 - cfg.min_precision))


def class_ap(samples: list[DetectionSample], class_ids: set[int], threshold_m: float,
             cfg: DetectionMetricConfig) -> float:
    """AP of one class (or a class group, matched as one class) at one distance threshold."""
    scores, flags, n_gt = [], [], 0
    for sample in samples:
        pred_keep = np.isin(sample.pred_class, list(class_ids))
        gt_keep = np.isin(sample.gt_class, list(class_ids))
        is_tp, _ = match_by_centre_distance(sample.pred_xy[pred_keep], sample.pred_score[pred_keep],
                                            sample.gt_xy[gt_keep], threshold_m)
        scores.append(sample.pred_score[pred_keep])
        flags.append(is_tp)
        n_gt += int(gt_keep.sum())
    return interpolated_ap(np.concatenate(scores), np.concatenate(flags), n_gt, cfg)


def detection_map(samples: list[DetectionSample], groups: dict[str, set[int]],
                  cfg: DetectionMetricConfig) -> pd.DataFrame:
    """
    AP table: one row per class (or group), one column per threshold, plus the mean.

    Args:
        samples: all evaluated samples.
        groups:  name -> class indices, e.g. {"car": {0}, ..., "motorcycle_group": {4, 5}}.

    Returns:
        DataFrame indexed by group name with columns "ap@<t>m" and "ap_mean".
    """
    table = {}
    for name, ids in groups.items():
        row = {f"ap@{t}m": class_ap(samples, ids, t, cfg) for t in cfg.dist_thresholds_m}
        row["ap_mean"] = nanmean_or_nan(list(row.values()))
        table[name] = row
    return pd.DataFrame.from_dict(table, orient="index")


def nanmean_or_nan(values: list[float]) -> float:
    """Mean ignoring NaN; NaN (without a warning) when every value is NaN."""
    finite = [v for v in values if not np.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


def class_groups(class_names: list[str], motorcycle_classes: list[str]) -> dict[str, set[int]]:
    """One group per fine class plus "motorcycle_group" (motorcycle + scooter, spec §16)."""
    groups = {name: {index} for index, name in enumerate(class_names)}
    groups["motorcycle_group"] = {class_names.index(name) for name in motorcycle_classes}
    return groups


def mean_ap(table: pd.DataFrame, class_names: list[str]) -> float:
    """mAP over the fine classes only (groups excluded), ignoring classes without ground truth."""
    return nanmean_or_nan(list(table.loc[class_names, "ap_mean"].to_numpy()))
