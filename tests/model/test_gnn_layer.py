"""Tests for model/gnn_layer.py: hand-computed attention and per-receiver normalisation."""
import math

import torch
from torch_geometric.utils import scatter

from ptw_risk.model.gnn_layer import AttentionSettings, EdgeAttentionLayer, LayerSizes


def make_toy_layer() -> EdgeAttentionLayer:
    """d = 2, one head; W_s = I, W_r = 0, W_e = 0, a = [1, 0]; LeakyReLU slope 0.2; beta = 1, eps = 0."""
    layer = EdgeAttentionLayer(LayerSizes(2, 1, 1, 1), AttentionSettings(0.0, 0.2, 1.0, 0.0))
    with torch.no_grad():
        layer.lin_sender.weight.copy_(torch.eye(2))
        layer.lin_sender.bias.zero_()
        layer.lin_receiver.weight.zero_()
        layer.lin_receiver.bias.zero_()
        layer.lin_edge.weight.zero_()
        layer.att.copy_(torch.tensor([[1.0, 0.0]]))
    return layer


def test_hand_computed_attention():
    # Receiver 0 gets messages from 1 (h = [2, 0], conf 1) and 2 (h = [-1, 0], conf 0.5).
    # logit_1 = LeakyReLU(2) + log 1 = 2;  logit_2 = 0.2 * (-1) + log 0.5 = -0.893147.
    # alpha_1 = 1 / (1 + exp(-2.893147)) = 0.947504;  message = 2 a1 - (1 - a1) = 1.842512.
    layer = make_toy_layer().eval()
    h = torch.tensor([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
    edge_index = torch.tensor([[1, 2], [0, 0]])
    msg = layer.attend(h, edge_index, torch.zeros(2, 1), torch.tensor([1.0, 1.0, 0.5]))
    assert torch.allclose(layer.last_attention[:, 0], torch.tensor([0.947504, 0.052496]), atol=1e-5)
    assert math.isclose(msg[0, 0].item(), 1.842512, abs_tol=1e-5)
    assert torch.allclose(msg[1:], torch.zeros(2, 2))  # no incoming edges -> no message


def test_attention_sums_to_one_per_receiver():
    torch.manual_seed(0)
    layer = EdgeAttentionLayer(LayerSizes(8, 3, 2, 2), AttentionSettings(0.0, 0.2, 1.0, 1e-3)).eval()
    edge_index = torch.tensor([[1, 2, 3, 0, 2, 0], [0, 0, 0, 1, 1, 3]])
    layer(torch.randn(5, 8), edge_index, torch.randn(6, 3), torch.rand(5))
    sums = scatter(layer.last_attention, edge_index[1], dim=0, dim_size=5, reduce="sum")  # [N, H]
    assert torch.allclose(sums[[0, 1, 3]], torch.ones(3, 2), atol=1e-6)
    assert torch.allclose(sums[[2, 4]], torch.zeros(2, 2))
