"""Tests for perception/visualize.py (metrics and figure)."""
import numpy as np

from ptw_risk.perception.visualize import (FrameDetections, average_precision, box_footprint, detection_metrics,
                                           frame_detections, frame_figure, map_confusion, map_ious, match_frame)


def box(x, y, yaw=0.0, w=2.0, l=4.0):
    return np.array([x, y, 0.0, w, l, 1.5, np.sin(yaw), np.cos(yaw), 0.0, 0.0])


def dets(gt, pred, conf, gt_labels=None, pred_labels=None):
    gt, pred = np.array(gt).reshape(-1, 10), np.array(pred).reshape(-1, 10)
    return FrameDetections(gt, np.zeros(len(gt), int) if gt_labels is None else np.array(gt_labels), pred,
                           np.zeros(len(pred), int) if pred_labels is None else np.array(pred_labels), np.array(conf))


def test_match_prefers_confident_and_respects_distance():
    det = dets([box(0, 0)], [box(0.5, 0), box(0.1, 0), box(10, 0)], [0.4, 0.9, 0.8])
    pred_to_gt, order = match_frame(det, 2.0)
    assert pred_to_gt.tolist() == [-1, 0, -1]
    assert order.tolist() == [1, 2, 0]


def test_average_precision_perfect_and_half():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == 1.0
    assert np.isclose(average_precision(np.array([0.9, 0.8]), np.array([True, False]), 2), 0.5)
    assert np.isnan(average_precision(np.zeros(0), np.zeros(0, bool), 0))


def test_detection_metrics_counts():
    det = dets([box(0, 0), box(20, 0)], [box(0.2, 0), box(5, 5)], [0.9, 0.5], gt_labels=[1, 0], pred_labels=[1, 2])
    m = detection_metrics([det], 2.0, 0.3)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["class_acc"] == 1.0
    assert m["pred_per_frame"] == 2 and m["gt_per_frame"] == 2


def test_frame_detections_filters_range_ego_and_conf():
    gt = np.stack([box(0, 0), box(60, 0), box(3, 3)])
    pred = np.stack([box(1, 1), box(1, 70)])
    det = frame_detections(gt, np.array([0, 1, 2]), np.array([True, False, False]), pred,
                           np.array([[0.0, 2.0], [3.0, 0.0]]), np.array([0.5, 0.9]), 51.2, 0.05)
    assert det.gt_labels.tolist() == [2] and len(det.pred_boxes) == 1 and det.pred_labels.tolist() == [1]


def test_map_iou():
    labels = np.array([[0, 0], [1, -1]])
    pred = np.array([[0, 1], [1, 1]])
    conf = map_confusion(pred, labels, 2, -1)
    assert conf.tolist() == [[1, 1], [0, 1]]
    ious = map_ious(conf, ["a", "b"])
    assert np.isclose(ious["iou_a"], 0.5) and np.isclose(ious["iou_b"], 0.5) and np.isclose(ious["miou"], 0.5)


def test_box_footprint_rotated():
    outline = box_footprint(box(0, 0, yaw=np.pi / 2, w=2.0, l=4.0))
    assert np.isclose(outline[:, 1].max(), 2.0) and np.isclose(outline[:, 0].max(), 1.0)


def test_frame_figure_renders():
    det = dets([box(5, 0)], [box(5.5, 0)], [0.9])
    labels = np.zeros((40, 20), int)
    fig = frame_figure(np.zeros((50, 100, 3)), np.array([[10.0, 20.0]]), np.array([[np.nan, np.nan]]), det,
                       labels, labels, ["car"], ["driveable"], (-30, 30, -15, 15), 51.2, -1, "t")
    fig.canvas.draw()
    assert np.asarray(fig.canvas.buffer_rgba()).shape[-1] == 4


def test_bev_iou_matrix_identical_shifted_and_far():
    from ptw_risk.perception.visualize import bev_iou_matrix

    iou = bev_iou_matrix(np.stack([box(0, 0)]), np.stack([box(0, 0), box(2, 0), box(50, 0), box(0, 0, yaw=np.pi / 2)]))
    assert np.isclose(iou[0, 0], 1.0) and np.isclose(iou[0, 1], 1 / 3) and iou[0, 2] == 0.0
    assert np.isclose(iou[0, 3], 4 / 12)  # 2x4 crossed with 4x2: 2x2 overlap


def test_match_frame_iou_greedy():
    from ptw_risk.perception.visualize import match_frame_iou

    det = dets([box(0, 0)], [box(0.2, 0), box(0, 0), box(2.5, 0)], [0.5, 0.9, 0.8])
    assert match_frame_iou(det, 0.5).tolist() == [-1, 0, -1]
    assert match_frame_iou(det, 0.99).tolist() == [-1, 0, -1]


def test_detection_breakdown_perfect_frame():
    from ptw_risk.perception.visualize import IOU_THRESHOLDS, detection_breakdown

    det = dets([box(0, 0), box(10, 0)], [box(0, 0), box(10, 0)], [0.9, 0.8], gt_labels=[0, 1], pred_labels=[0, 1])
    m, curves = detection_breakdown([det], ["car", "ped"], 0.3)
    assert all(np.isclose(m[f"ap_iou_{t:g}"], 1.0) for t in IOU_THRESHOLDS)
    assert np.isclose(m["iou_matched"], 1.0) and np.isclose(m["iou_best_gt"], 1.0)
    assert np.isclose(m["translation_err_m"], 0.0) and np.isclose(m["orientation_err_rad"], 0.0)
    assert np.isclose(m["class_ap/car"], 1.0) and np.isclose(m["class_ap/ped"], 1.0)
    assert "IoU 0.5" in curves and "dist 2 m" in curves


def test_map_class_stats_and_plots_render():
    from ptw_risk.perception.visualize import (confusion_figure, detection_pr_figure, figure_to_rgb,
                                               iou_bar_figure, map_class_stats)

    conf = np.array([[3, 1], [0, 4]])
    stats = map_class_stats(conf, ["a", "b"])
    assert np.isclose(stats["pixel_acc"], 7 / 8) and np.isclose(stats["recall_a"], 0.75)
    assert np.isclose(stats["precision_b"], 0.8) and np.isclose(stats["gt_share_a"], 0.5)
    assert figure_to_rgb(confusion_figure(conf, ["a", "b"], "t")).ndim == 3
    assert figure_to_rgb(iou_bar_figure(map_ious(conf, ["a", "b"]), ["a", "b"], "t")).ndim == 3
    curves = {"dist 2 m": (np.array([0, 0.5]), np.array([1.0, 1.0]))}
    assert figure_to_rgb(detection_pr_figure(curves, {"ap_dist_2m": 0.5}, "t")).ndim == 3
