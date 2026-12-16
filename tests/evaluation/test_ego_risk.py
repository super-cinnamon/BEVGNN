"""Tests for evaluation/ego_risk.py (ego-centred pair slices, end-to-end metrics)."""
import numpy as np
import pandas as pd

from ptw_risk.evaluation.ego_risk import (attach_gt_geometry, e2e_average_precision, ego_risk_metrics,
                                          in_graph_slice_metrics, slice_masks)


def edges_frame(rows):
    cols = ["sample_token", "sender_gt", "receiver_gt", "score", "label", "sender_ego", "receiver_ego",
            "sender_dist_m", "receiver_dist_m"]
    return pd.DataFrame(rows, columns=cols)


def test_slice_masks():
    e = edges_frame([["s", 1, 0, 0.9, 1, False, True, 5.0, 0.0],
                     ["s", 1, 2, 0.5, 0, False, False, 5.0, 15.0],
                     ["s", 3, 2, 0.4, 0, False, False, 30.0, 15.0]])
    m = slice_masks(e, [10.0, 20.0])
    assert m["ego"].tolist() == [True, False, False]
    assert m["near_10m"].tolist() == [True, False, False]
    assert m["near_20m"].tolist() == [True, True, False]
    assert m["ego_near_20m"].tolist() == [True, False, False]


def test_e2e_counts_missing_pairs():
    # two risky ego pairs in the ground truth, only one has an edge (ranked first): recall caps at 0.5
    edges = edges_frame([["s", 1, 0, 0.9, 1, False, True, 5.0, 0.0],
                         ["s", 2, 0, 0.3, 0, False, True, 8.0, 0.0]])
    gt = edges_frame([["s", 1, 0, np.nan, 1, False, True, 5.0, 0.0],
                      ["s", 4, 0, np.nan, 1, False, True, 6.0, 0.0]]).drop(columns=["score", "label"])
    table = ego_risk_metrics(edges, gt, [10.0], [0.5])
    row = table.loc["ego"]
    assert row["ap"] == 1.0 and row["n_gt_risky"] == 2 and row["in_graph"] == 0.5
    assert np.isclose(row["e2e_ap"], 0.5) and np.isclose(row["e2e_recall@p0.50"], 0.5)
    assert e2e_average_precision(np.zeros(0), np.zeros(0, int), 3) == 0.0


def test_attach_gt_geometry_keeps_false_positive_values():
    agents = pd.DataFrame({"sample_token": ["s", "s"], "gt": [0, 1], "is_ego": [True, False], "dist_m": [0.0, 7.0]})
    edges = edges_frame([["s", 1, 0, 0.9, 1, False, False, 9.0, 3.0],
                         ["s", -1, 0, 0.2, 0, False, False, 40.0, 3.0]])
    out = attach_gt_geometry(edges, agents)
    assert out["sender_dist_m"].tolist() == [7.0, 40.0]
    assert out["receiver_ego"].tolist() == [True, True] and out["receiver_dist_m"].tolist() == [0.0, 0.0]


def test_in_graph_slice_metrics_keys():
    e = edges_frame([["s", 1, 0, 0.9, 1, False, True, 5.0, 0.0], ["s", 1, 2, 0.5, 0, False, False, 5.0, 15.0]])
    m = in_graph_slice_metrics(e, [10.0])
    assert set(m) == {"ego_pair_ap", "near_10m_pair_ap", "ego_near_10m_pair_ap", "ego_ring_10m_pair_ap"} and m["ego_pair_ap"] == 1.0
