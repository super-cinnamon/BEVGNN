"""Tests for model/heads.py, losses.py, baselines.py and risk_model.py."""
import math

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from ptw_risk.model.baselines import categorical_edge_attr, no_edge_config
from ptw_risk.model.config_schema import CategoricalEdgesConfig, load_gnn_config, load_heads_config
from ptw_risk.model.heads import scene_risk
from ptw_risk.model.losses import UncertaintyWeighting, focal_loss
from ptw_risk.model.risk_model import build_risk_model
from tests.model.synthetic import make_graph


def test_scene_max_and_culprit_on_batch():
    # Graph 0: nodes 0 (ego), 1, 2. Graph 1: nodes 3, 4 (ego). Graph 2: node 5 (ego), 6, no edge into ego.
    edge_index = torch.tensor([[1, 2, 0, 3, 5], [0, 0, 1, 4, 6]])
    logits = torch.tensor([0.5, 2.0, 5.0, -1.0, 3.0])
    is_ego = torch.tensor([1, 0, 0, 0, 1, 1, 0], dtype=torch.bool)
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    scene, culprit = scene_risk(logits, edge_index, is_ego, batch, 3, -10.0)
    assert torch.allclose(scene, torch.tensor([2.0, -1.0, -10.0]))
    assert culprit.tolist() == [2, 3, -1]


def test_focal_reduces_to_scaled_bce_when_gamma_zero():
    logits, targets = torch.tensor([0.3, -1.2, 2.0]), torch.tensor([1.0, 0.0, 1.0])
    expected = 0.5 * F.binary_cross_entropy_with_logits(logits, targets)
    assert torch.isclose(focal_loss(logits, targets, 0.5, 0.0), expected)


def test_uncertainty_weighting_formula():
    weighting = UncertaintyWeighting(("a", "b"), 0.0)
    with torch.no_grad():
        weighting.log_vars.copy_(torch.tensor([0.0, math.log(2.0)]))
    total = weighting({"a": torch.tensor(3.0), "b": torch.tensor(4.0)})
    assert math.isclose(total.item(), 3.0 + 4.0 / 2.0 + math.log(2.0), rel_tol=1e-6)


def test_categorical_edges():
    cfg = CategoricalEdgesConfig(True, [4.0, 7.0], 4)
    pos = torch.tensor([[0.0, 0.0], [0.0, 5.0], [-10.0, 0.0]])
    heading = torch.zeros(3)
    attr = categorical_edge_attr(pos, heading, torch.tensor([[1, 2], [0, 0]]), cfg)
    # Node 1 is 5 m to the left (bin 1, sector left = 1); node 2 is 10 m behind (bin 2, sector rear = 2).
    assert attr.tolist() == [[0, 1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1, 0]]


def test_forward_shapes_batched_and_no_edge_baseline():
    batch = Batch.from_data_list([make_graph(4, 0), make_graph(3, 1)])
    gnn_cfg, heads_cfg = load_gnn_config(), load_heads_config()
    for cfg in (gnn_cfg, no_edge_config(gnn_cfg)):
        out = build_risk_model(cfg, heads_cfg, batch).eval()(batch)
        assert out["node_logits"].shape == (7, 9) and out["pair_logits"].shape == (18,)
        assert out["scene_logit"].shape == (2,) and out["culprit"].shape == (2,)
        assert out["culprit"][1] >= 4  # culprit of graph 1 is one of its own nodes
