"""Edge features with hand-computed values (spec §13.3)."""
from dataclasses import replace

import numpy as np
import torch

from ptw_risk.graphs.config_schema import load_features_config
from ptw_risk.graphs.edge_features import (EDGE_CLOSING, EDGE_CONF, EDGE_D_STAR, EDGE_DIM, EDGE_DIST,
                                           EDGE_LANE_UNKNOWN, EDGE_REL_POS_X, EDGE_REL_POS_Y, EDGE_REL_VEL_X,
                                           EDGE_REL_VEL_Y, EDGE_T_STAR, closest_approach, edge_features)
from ptw_risk.graphs.lane_relation import (LANE_ADJACENT, LANE_OTHER, LANE_SAME, LANE_UNKNOWN,
                                           lane_relation_ids, lane_relation_onehot)

CFG = replace(load_features_config(), normalise_edges=False)


def two_agents():
    # Receiver i = 0 at origin heading +90 deg (facing +y), moving (0, 2).
    # Sender j = 1 at (3, 4) moving (0, -2): p = (3, 4), v = (0, -4).
    pos = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    vel = torch.tensor([[0.0, 2.0], [0.0, -2.0]])
    yaw = torch.tensor([np.pi / 2, 0.0])
    conf = torch.tensor([1.0, 0.5])
    return pos, vel, yaw, conf, torch.tensor([[1], [0]])


def test_hand_computed_edge():
    pos, vel, yaw, conf, edge_index = two_agents()
    lanes = lane_relation_onehot(np.array([-1, -1]), np.zeros(2, int), np.zeros(2, bool), edge_index.numpy())
    feat = edge_features(pos, vel, yaw, conf, lanes, edge_index, CFG)[0]
    assert feat.shape == (EDGE_DIM,)
    assert np.isclose(feat[EDGE_DIST], 5.0)
    assert np.isclose(feat[EDGE_CLOSING], 16 / 5)  # -p.v/|p| = 16/5
    assert np.isclose(feat[EDGE_T_STAR], 1.0)  # -p.v/|v|^2 = 16/16
    assert np.isclose(feat[EDGE_D_STAR], 3.0)  # (3, 4) + (0, -4) = (3, 0)
    # Receiver faces +y: R(-90 deg) maps (3, 4) -> (4, -3) and (0, -4) -> (-4, 0).
    assert np.allclose(feat[[EDGE_REL_POS_X, EDGE_REL_POS_Y]], [4.0, -3.0], atol=1e-5)
    assert np.allclose(feat[[EDGE_REL_VEL_X, EDGE_REL_VEL_Y]], [-4.0, 0.0], atol=1e-5)
    assert np.isclose(feat[EDGE_CONF], 0.5) and feat[EDGE_LANE_UNKNOWN] == 1.0


def test_normalised_edge():
    pos, vel, yaw, conf, edge_index = two_agents()
    cfg = load_features_config()
    lanes = np.zeros((1, 4), np.float32)
    feat = edge_features(pos, vel, yaw, conf, lanes, edge_index, cfg)[0]
    assert np.isclose(feat[EDGE_DIST], 5.0 / 50.0) and np.isclose(feat[EDGE_T_STAR], 1.0 / 5.0)


def test_closest_approach_clips_to_horizon():
    t, d = closest_approach(torch.tensor([[100.0, 0.0]]), torch.tensor([[-1.0, 0.0]]), 5.0)
    assert t[0] == 5.0 and np.isclose(d[0], 95.0)


def test_lane_relations():
    road = np.array([1, 1, 1, 1, 2])
    lane = np.array([-1, -1, -2, 1, -1])
    known = np.array([True, True, True, True, False])
    edges = np.array([[1, 2, 3, 2, 4], [0, 0, 0, 3, 0]])
    assert list(lane_relation_ids(road, lane, known, edges)) == [LANE_SAME, LANE_ADJACENT, LANE_ADJACENT,
                                                                  LANE_OTHER, LANE_UNKNOWN]
