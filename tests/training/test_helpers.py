"""Tests for training/freeze.py, optim.py, checkpoints.py, graph_dataset.py and loop.is_improvement."""
import math

import pytest
import torch
from torch import nn

from ptw_risk.training.checkpoints import load_checkpoint, save_checkpoint
from ptw_risk.training.freeze import apply_freeze, count_parameters
from ptw_risk.training.graph_dataset import select_fraction, zero_query_vectors
from ptw_risk.training.loop import is_improvement
from ptw_risk.training.optim import LrGroup, build_param_groups
from tests.model.synthetic import make_graph


def toy_model() -> nn.Module:
    model = nn.Module()
    model.encoder = nn.Linear(2, 2)   # 6 parameters
    model.head = nn.Linear(2, 1)      # 3 parameters
    return model


def test_freeze_by_prefix():
    model = toy_model()
    apply_freeze(model, ["head."])
    assert count_parameters(model) == (3, 9)
    assert not model.encoder.weight.requires_grad and model.head.bias.requires_grad


def test_param_groups_ratio_and_unmatched():
    model = toy_model()
    groups = build_param_groups(model, [LrGroup(["head."], 2e-3, 0.0), LrGroup(["encoder."], 1e-4, 0.0)])
    assert [g["lr"] for g in groups] == [2e-3, 1e-4] and [len(g["params"]) for g in groups] == [2, 2]
    with pytest.raises(ValueError):
        build_param_groups(model, [LrGroup(["head."], 1e-3, 0.0)])


def test_checkpoint_round_trip(tmp_path):
    model, other = toy_model(), toy_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    save_checkpoint(tmp_path / "c.pt", model, opt, 3, {"ap": 0.5})
    info = load_checkpoint(tmp_path / "c.pt", other)
    assert info == {"epoch": 3, "metrics": {"ap": 0.5}}
    assert torch.equal(other.head.weight, model.head.weight)


def test_select_fraction_is_nested_and_seeded():
    scenes = [f"s{i}" for i in range(8)]
    quarter, half = select_fraction(scenes, 0.25, 1), select_fraction(scenes, 0.5, 1)
    assert len(quarter) == 2 and len(half) == 4 and set(quarter) <= set(half)
    assert select_fraction(scenes, 1.0, 1) == scenes


def test_zero_query_vectors():
    graph = zero_query_vectors([make_graph()], (0, 4))[0]
    assert graph.x_hist[..., :4].abs().sum() == 0 and graph.x_hist[..., 4:].abs().sum() > 0


def test_is_improvement():
    assert is_improvement(0.5, math.nan, "max") and not is_improvement(math.nan, 0.1, "max")
    assert is_improvement(0.1, 0.2, "min") and not is_improvement(0.1, 0.2, "max")
