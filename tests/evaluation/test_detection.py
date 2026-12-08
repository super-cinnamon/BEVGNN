"""Tests for detection.py, detection_by_direction.py and ego_metrics.py."""
import math

import numpy as np

from ptw_risk.evaluation.config_schema import DetectionMetricConfig, DirectionConfig, EgoMetricConfig
from ptw_risk.evaluation.detection import (DetectionSample, class_ap, class_groups, detection_map,
                                           interpolated_ap, match_by_centre_distance)
from ptw_risk.evaluation.detection_by_direction import recall_by_direction
from ptw_risk.evaluation.ego_metrics import ego_coverage, ego_fp_rate_3d, near_ego_recall

PLAIN = DetectionMetricConfig([2.0], 0.0, 0.0, 101)
NUSC = DetectionMetricConfig([0.5, 1.0, 2.0, 4.0], 0.1, 0.1, 101)


def test_centre_distance_matching_is_greedy_by_score():
    # Two predictions near one ground truth: the higher score wins even if farther.
    pred = np.array([[1.0, 0.0], [0.2, 0.0]])
    is_tp, matched = match_by_centre_distance(pred, np.array([0.9, 0.5]), np.array([[0.0, 0.0]]), 2.0)
    assert is_tp.tolist() == [True, False] and matched.tolist() == [True]
    is_tp, _ = match_by_centre_distance(pred, np.array([0.9, 0.5]), np.array([[0.0, 0.0]]), 0.5)
    assert is_tp.tolist() == [False, True]


def test_interpolated_ap_hand_computed():
    # TP, FP, TP with 2 ground truths: envelope 1.0 for r <= 0.5 (51 grid points), 2/3 above (50).
    ap = interpolated_ap(np.array([0.9, 0.8, 0.7]), np.array([True, False, True]), 2, PLAIN)
    assert math.isclose(ap, (51 + 50 * 2 / 3) / 101)


def test_perfect_detection_has_ap_one_with_nuscenes_settings():
    sample = DetectionSample("s", np.array([[5.0, 0.0]]), np.array([0.9]), np.array([0]),
                             np.array([[5.3, 0.0]]), np.array([0]))
    table = detection_map([sample], class_groups(["car", "motorcycle"], ["motorcycle"]), NUSC)
    assert math.isclose(table.loc["car", "ap@0.5m"], 1.0) and math.isclose(table.loc["car", "ap_mean"], 1.0)
    assert math.isnan(table.loc["motorcycle_group", "ap_mean"])  # no ground truth


def test_motorcycle_group_merges_classes():
    # Prediction says class 1 (motorcycle), ground truth is class 2 (scooter): wrong per class, right as group.
    sample = DetectionSample("s", np.array([[3.0, 0.0]]), np.array([0.8]), np.array([1]),
                             np.array([[3.0, 0.0]]), np.array([2]))
    assert class_ap([sample], {2}, 2.0, PLAIN) == 0.0
    assert class_ap([sample], {1, 2}, 2.0, PLAIN) == 1.0


def test_recall_by_direction():
    # GT ahead (detected) and GT behind-left (missed); 4 bins of 90 deg starting at -180.
    sample = DetectionSample("s", np.array([[10.0, 0.0]]), np.array([0.9]), np.array([0]),
                             np.array([[10.0, 0.0], [-5.0, 5.0]]), np.array([0, 0]))
    table = recall_by_direction([sample], DirectionConfig(4, 2.0))
    assert table.n_gt.tolist() == [0, 0, 1, 1] and table.recall.iloc[2] == 1.0 and table.recall.iloc[3] == 0.0


def test_ego_metrics():
    cfg = EgoMetricConfig(0.5, 1.5, 3.0, 2.0)
    mask = np.zeros((10, 10), bool)
    mask[5:, :] = True
    coverage = ego_coverage(np.array([[0, 5, 10, 10], [0, 0, 10, 10], [0, 0, 10, 5]], float), mask)
    assert np.allclose(coverage, [1.0, 0.5, 0.0])
    sample = DetectionSample("s", np.array([[0.5, 0.0], [2.5, 0.0]]), np.array([0.9, 0.8]), np.array([0, 0]),
                             np.array([[2.4, 0.0], [0.0, 2.9]]), np.array([0, 0]))
    assert ego_fp_rate_3d([sample], cfg)["ego_fp3d_per_frame"] == 1.0
    # GT at (2.4, 0) matched by (2.5, 0); GT at (0, 2.9) is 3.0 m from the leftover (0.5, 0) -> missed.
    assert near_ego_recall([sample], cfg) == 0.5
