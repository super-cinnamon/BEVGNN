"""Tests for project_boxes, iou360, query_track_match and query_gt_match."""
import numpy as np
import pandas as pd

from ptw_risk.matching.config_schema import MatchingConfig, load_matching_config
from ptw_risk.matching.iou360 import iou360, mot_to_xyxy
from ptw_risk.matching.project_boxes import project_boxes_equirect
from ptw_risk.matching.query_gt_match import match_queries_to_gt
from ptw_risk.matching.query_track_match import match_queries_to_tracks

W, H = 2000, 1000


def box10(x, y, yaw=0.0, w=2.0, l=4.0, h=1.5, z=0.75):
    return np.array([x, y, z, w, l, h, np.sin(yaw), np.cos(yaw), 0.0, 0.0])


def test_box_ahead_projects_around_centre():
    out = project_boxes_equirect(box10(10.0, 0.0)[None], np.array([0, 0, 0.75]), W, H)[0]
    assert out[0] < W / 2 < out[2]
    assert out[1] < H / 2 < out[3]
    # Nearest face at x = 8 m, half width 1 m -> half angle atan(1/8).
    assert np.isclose(out[2] - W / 2, np.arctan(1 / 8) / (2 * np.pi) * W)


def test_box_behind_crosses_the_seam():
    out = project_boxes_equirect(box10(-10.0, 0.0)[None], np.zeros(3), W, H)[0]
    assert out[0] < W < out[2]


def test_iou360_and_mot_conversion():
    tracks = pd.DataFrame({"x": [1990.0], "y": [0.0], "w": [20.0], "h": [10.0]})
    boxes = mot_to_xyxy(tracks)
    assert np.allclose(boxes, [[1990, 0, 2010, 10]])
    assert np.isclose(iou360(np.array([[0.0, 0, 10, 10]]), boxes, W)[0, 0], 0.5)


def test_query_track_match():
    cfg = MatchingConfig(0.3, 2.0, W, H, (0.0, 0.0, 1.4))
    queries = np.array([[100.0, 0, 200, 100], [500, 0, 600, 100], [1000, 0, 1100, 100]])
    tracks = pd.DataFrame({"track_id": [7, 9], "x": [110.0, 560.0], "y": [0.0, 0.0], "w": [100.0, 100.0],
                           "h": [100.0, 100.0], "cls": [3, 1]})
    match = match_queries_to_tracks(queries, tracks, cfg)
    # Query 0: IoU 90/110 = 0.82 -> track 7; query 1: IoU 40/160 = 0.25 < 0.3 -> rejected.
    assert list(match.track_id) == [7, -1, -1] and list(match.coco_class) == [3, -1, -1]
    assert np.isclose(match.iou[0], 90 / 110)


def test_query_gt_match():
    queries = np.array([[0.0, 0.0], [10.0, 0.0], [30.0, 0.0]])
    gt = np.array([[10.5, 0.0], [0.4, 0.3], [50.0, 0.0]])
    assert list(match_queries_to_gt(queries, gt, 2.0)) == [1, 0, -1]
    assert list(match_queries_to_gt(queries, np.zeros((0, 2)), 2.0)) == [-1, -1, -1]


def test_config_loads():
    assert load_matching_config().query_track_min_iou == 0.3
