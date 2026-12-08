"""Tests for graph_recall.py, tracking.py, compute_cost.py, learning_curve.py, benchmark_report.markdown_table."""
import math

import pandas as pd
import torch
from torch_geometric.data import Data

from ptw_risk.common.io.json_io import write_json
from ptw_risk.evaluation.benchmark_report import markdown_table
from ptw_risk.evaluation.compute_cost import format_tokens
from ptw_risk.evaluation.config_schema import ComputeConfig
from ptw_risk.evaluation.graph_recall import graph_recall
from ptw_risk.evaluation.learning_curve import learning_curve_table
from ptw_risk.evaluation.tracking import tracking_metrics


def test_graph_recall_hand_computed():
    # Nodes: gt instances 7 (ego), 3, -1 (false positive). Edges 3 -> 7 and FP -> 7.
    graph = Data(edge_index=torch.tensor([[1, 2], [0, 0]]), gt_instance=torch.tensor([7, 3, -1]),
                 sample_token="s0", num_nodes=3)
    risky = {("s0", 3, 7), ("s0", 7, 3), ("s0", 5, 7)}  # 5 was never detected
    recall, missed = graph_recall([graph], risky, directed=True)
    assert math.isclose(recall, 1 / 3) and missed == [("s0", 5, 7), ("s0", 7, 3)]
    recall, _ = graph_recall([graph], risky, directed=False)
    assert math.isclose(recall, 2 / 3)


def mot(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "w", "h"])


def test_tracking_perfect_and_switch_across_seam():
    W = 1000
    gt = mot([[1, 1, 990, 0, 20, 10], [2, 1, 995, 0, 20, 10], [3, 1, 0, 0, 20, 10]])
    # Hypothesis box at frame 3 is the wrapped version of an unwrapped box (seam-aware IoU = 1).
    perfect = mot([[1, 5, 990, 0, 20, 10], [2, 5, 995, 0, 20, 10], [3, 5, 1000, 0, 20, 10]])
    switched = mot([[1, 5, 990, 0, 20, 10], [2, 5, 995, 0, 20, 10], [3, 6, 0, 0, 20, 10]])
    result = tracking_metrics({"a": (gt, perfect), "b": (gt, switched)}, W, 0.5)
    assert result.loc["a", "idf1"] == 1.0 and result.loc["a", "num_switches"] == 0
    assert result.loc["b", "num_switches"] == 1 and math.isclose(result.loc["b", "idf1"], 2 / 3)


def test_visual_tokens():
    cfg = ComputeConfig(14, 2, 0, 1)
    tokens = format_tokens({"nuscenes6": {"views": 6, "width": 896, "height": 512}}, cfg)
    assert tokens["nuscenes6"] == 6 * 32 * 19  # ceil(896/28) = 32, ceil(512/28) = 19


def test_learning_curve(tmp_path):
    for fraction, values in ((0.25, [0.1, 0.3]), (1.0, [0.5, float("nan")])):
        write_json([{"epoch": e, "val_pair_ap": v} for e, v in enumerate(values)], tmp_path / str(fraction) / "history.json")
    table = learning_curve_table({1.0: tmp_path / "1.0", 0.25: tmp_path / "0.25"}, "val_pair_ap", "max")
    assert table.fraction.tolist() == [0.25, 1.0] and table.val_pair_ap.tolist() == [0.3, 0.5]


def test_markdown_table():
    text = markdown_table(pd.DataFrame({"ap": [0.5]}, index=["all"]))
    assert text.splitlines()[2] == "| all | 0.500 |"
