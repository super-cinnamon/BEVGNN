"""ego_filter.py: 50% overlap rule (seam-aware) and 1.5 m radius rule."""
import logging

import numpy as np
import pandas as pd

from ptw_risk.tracking.config_schema import load_tracker_config
from ptw_risk.tracking.ego_filter import (ego_overlap_fraction, filter_mot_frame, keep_by_ego_mask,
                                          keep_by_ego_radius)

CFG = load_tracker_config().ego_filter


def ego_mask():
    mask = np.zeros((10, 20), np.uint8)
    mask[5:10, 0:10] = 2  # ego rider pixels: bottom-left quarter
    return mask


def test_overlap_fraction_hand_values():
    boxes = np.array([[0, 5, 10, 10], [0, 0, 10, 10], [10, 0, 20, 10], [5, 5, 15, 10]], float)
    assert np.allclose(ego_overlap_fraction(boxes, ego_mask()), [1.0, 0.5, 0.0, 0.5])


def test_overlap_box_crossing_the_seam():
    # x from 15 to 25 on a W = 20 panorama: columns 15..19 (no ego) and 0..4 (ego in rows 5..9).
    frac = ego_overlap_fraction(np.array([[15, 5, 25, 10]], float), ego_mask())
    assert np.isclose(frac[0], 0.5)


def test_keep_rule_is_strictly_more_than_half(caplog):
    boxes = np.array([[0, 5, 10, 10], [0, 0, 10, 10]], float)
    with caplog.at_level(logging.INFO):
        keep = keep_by_ego_mask(boxes, ego_mask(), CFG, "frame 1")
    assert keep.tolist() == [False, True] and "ego filter 2D fired" in caplog.text


def test_filter_mot_frame():
    det = pd.DataFrame({"frame": [1, 1], "track_id": [1, 2], "x": [0.0, 10.0], "y": [5.0, 0.0],
                        "w": [10.0, 10.0], "h": [5.0, 10.0]})
    assert filter_mot_frame(det, ego_mask(), CFG).track_id.tolist() == [2]


def test_radius_rule():
    keep = keep_by_ego_radius(np.array([[0.5, 0.5], [1.2, 1.0], [3.0, 0.0]]), CFG, "s")
    assert keep.tolist() == [False, True, True]
