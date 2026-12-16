"""Tests for the ego-centred Stage 2 options: detection filters, ego edges, rider signals on node cards."""
from dataclasses import replace

import numpy as np
import torch

from ptw_risk.graphs.agents_from_queries import keep_detections
from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.graphs.edge_rules import select_edges
from ptw_risk.graphs.ego_node import EGO_DYNAMICS_DIM, EGO_DYNAMICS_SCALE, EgoInputs, ego_row


def test_keep_detections_near_far_and_range_edge():
    builder = replace(load_builder_config(), far_confidence_floor=0.3, near_radius_m=20.0, range_edge_m=51.0)
    pos = np.array([[5.0, 0.0], [30.0, 0.0], [30.0, 0.0], [51.25, 4.0], [5.0, 0.0]])
    conf = np.array([0.25, 0.25, 0.35, 0.9, 0.1])
    assert keep_detections(pos, conf, 0.2, builder).tolist() == [True, False, True, False, False]
    assert keep_detections(pos, conf, 0.2).tolist() == [True, True, True, True, False]  # old behaviour


def test_ego_edges_added_within_radius():
    builder = replace(load_builder_config(), edge_rule="radius", radius_m=1.0, ego_edge_radius_m=20.0)
    pos = torch.tensor([[0.0, 0.0], [10.0, 0.0], [30.0, 0.0]])
    edges = select_edges(pos, torch.zeros(3, 2), builder, 5.0, torch.tensor([True, False, False]))
    assert sorted(map(tuple, edges.T.tolist())) == [(0, 1), (1, 0)]


def test_ego_row_carries_normalised_dynamics_and_cards_grow():
    from ptw_risk.graphs.node_input import card_dim

    ego = EgoInputs("s", np.eye(4), 5.0, np.array([0.8, 2.0]), dynamics=np.array([2.5, 0.1, 0.05, 0.5, 0.0, 0.0]))
    row = ego_row(ego, np.zeros(6), 4, 3, -2)
    assert np.allclose(row["ego_dyn"][0], ego.dynamics / EGO_DYNAMICS_SCALE)
    features = load_features_config()
    assert not features.use_ego_dynamics
    assert card_dim(4, 3, 6, True, True) == card_dim(4, 3, 6, True) + EGO_DYNAMICS_DIM
