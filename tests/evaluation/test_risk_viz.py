"""Tests for evaluation/risk_viz.py."""
import numpy as np
import torch
from torch_geometric.data import Data

from ptw_risk.evaluation.risk_viz import (figure_rgb, graph_figure, loss_weight_metrics, pick_graphs, pr_figure,
                                          pr_points, recall_rows)
from ptw_risk.model.losses import UncertaintyWeighting


def graph(scene, risky, edges=3):
    return Data(pos=torch.tensor([[0.0, 0.0], [10.0, 2.0], [-5.0, -3.0]]), edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]])[:, :edges],
                y_pair=torch.tensor([1.0] * risky + [0.0] * (edges - risky)), is_ego=torch.tensor([True, False, False]),
                n_risky_gt=torch.tensor([risky + 1]), n_risky_covered=torch.tensor([risky]), y_scene=torch.tensor([1.0]),
                scene_token=scene, num_nodes=3)


def test_pr_points():
    precision, recall = pr_points(np.array([0.9, 0.5, 0.1]), np.array([1, 0, 1]))
    assert np.allclose(precision, [1.0, 0.5, 2 / 3]) and np.allclose(recall, [0.5, 0.5, 1.0])


def test_pick_graphs_prefers_risky_distinct_scenes():
    graphs = [graph("a", 1), graph("a", 2), graph("b", 0), graph("c", 1)]
    assert pick_graphs(graphs, 2) == [1, 3]
    assert len(pick_graphs(graphs, 4)) == 4


def test_recall_rows():
    rows = recall_rows({"val": [graph("t1", 1), graph("t1", 2)]}, {"t1": "scene_one"})
    assert rows == [["val", "scene_one", 5, 3, 0.6, 2]]


def test_loss_weight_metrics():
    class Loss:
        weighting = UncertaintyWeighting(("pair", "scene"), 0.0)

    m = loss_weight_metrics(Loss())
    assert m["loss_weights/weight_pair"] == 1.0 and m["loss_weights/log_var_scene"] == 0.0
    assert loss_weight_metrics(object()) == {}


def test_figures_render():
    rgb = figure_rgb(graph_figure(graph("a", 1), np.array([0.9, 0.1, 0.5]), 0.7, "t"))
    assert rgb.ndim == 3 and rgb.shape[-1] == 3
    curves = {"pairs": (np.array([0.9, 0.2]), np.array([1, 0]), 1.0), "scenes": (np.zeros(0), np.zeros(0), np.nan)}
    assert figure_rgb(pr_figure(curves, "t")).shape[-1] == 3
