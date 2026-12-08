"""Spec §21 numbers on the reference scene: closest approach and edge counts per rule."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.graphs.edge_features import closest_approach
from ptw_risk.graphs.edge_rules import select_edges
from tests.fixtures.reference_scene import (AGENT_NAMES, EXPECTED_CLOSEST_APPROACH, EXPECTED_EDGE_COUNTS,
                                            POSITIONS_M, VELOCITIES_MPS)

POS = torch.tensor(POSITIONS_M, dtype=torch.float32)
VEL = torch.tensor(VELOCITIES_MPS, dtype=torch.float32)


def approach_to_you(name: str) -> tuple[float, float]:
    k = AGENT_NAMES.index(name)
    t, d = closest_approach((POS[k] - POS[0])[None], (VEL[k] - VEL[0])[None], horizon_s=5.0)
    return float(t[0]), float(d[0])


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_closest_approach(name):
    t_star_s, d_star_m = approach_to_you(name)
    expected_t, expected_d = EXPECTED_CLOSEST_APPROACH[name]
    assert round(t_star_s, 2) == expected_t and round(d_star_m, 2) == expected_d


def test_bike_f_separating():
    assert approach_to_you("F")[0] == 0.0


@pytest.mark.parametrize("rule", ["radius", "knn", "future_closeness", "all"])
def test_edge_counts(rule):
    builder = replace(load_builder_config(), edge_rule=rule)
    horizon_s = load_features_config().horizon_s
    edge_index = select_edges(POS, VEL, builder, horizon_s)
    assert edge_index.shape[1] == EXPECTED_EDGE_COUNTS[rule]
    assert (edge_index[0] != edge_index[1]).all()


def test_knn_gives_two_senders_per_receiver():
    builder = replace(load_builder_config(), edge_rule="knn")
    edge_index = select_edges(POS, VEL, builder, 5.0)
    assert torch.bincount(edge_index[1], minlength=7).tolist() == [2] * 7


def test_undirected_storage_halves_symmetric_rules():
    builder = replace(load_builder_config(), edge_rule="all", directed=False)
    edge_index = select_edges(POS, VEL, builder, 5.0)
    assert edge_index.shape[1] == 18 and (edge_index[0] < edge_index[1]).all()


def test_future_closeness_pairs():
    edge_index = select_edges(POS, VEL, load_builder_config(), 5.0)
    pairs = {tuple(sorted((AGENT_NAMES[j], AGENT_NAMES[i]))) for j, i in edge_index.T.tolist()}
    expected = {("A", "You"), ("B", "You"), ("C", "You"), ("D", "You"), ("A", "B"), ("A", "D"), ("B", "C"), ("C", "D")}
    assert pairs == expected
