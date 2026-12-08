"""build_graph + label_transfer on the reference scene."""
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from ptw_risk.common.schemas import ACTION_COLUMNS, PAIR_LABEL_COLUMNS
from ptw_risk.graphs.build_graph import build_graph
from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.graphs.edge_features import EDGE_DIM
from ptw_risk.graphs.label_transfer import SampleLabels, attach_labels
from tests.fixtures.reference_scene import AGENT_NAMES, reference_frame_agents

FEAT = replace(load_features_config(), query_dim=4)
BUILDER = load_builder_config()


def pair_row(sender, receiver, conflict, complete=True):
    values = dict.fromkeys(PAIR_LABEL_COLUMNS, 0)
    values.update(sender_instance=sender, receiver_instance=receiver, y_conflict=conflict, future_complete=complete)
    return values


def labels_for(agents):
    # Ego token "ego"; A = g1 conflicts with the ego (both directions); E = g5 vs B = g2 is
    # risky but they are 56 m apart -> no edge -> a miss. F = g6 is made a false positive.
    pairs = pd.DataFrame([pair_row("g1", "ego", True), pair_row("ego", "g1", True), pair_row("g2", "ego", False),
                          pair_row("g3", "ego", False, complete=False), pair_row("g5", "g2", True)])
    actions = pd.DataFrame([["sc", "s0", "g1", "moving", 0], ["sc", "s0", "g1", "turning", 3],
                            ["sc", "s0", "ego", "moving", 0]], columns=ACTION_COLUMNS)
    index = {t: k for k, t in enumerate(["ego", "g1", "g2", "g3", "g4", "g5"])}
    return SampleLabels(pairs, actions, "ego", index, n_actions=8)


def built():
    agents = reference_frame_agents()
    agents.gt_token[6] = ""  # Bike F is a false positive
    data = build_graph([agents], BUILDER, FEAT, scene_token="sc")
    return agents, attach_labels(data, agents, labels_for(agents))


def edge_label(data, sender, receiver):
    j, i = AGENT_NAMES.index(sender), AGENT_NAMES.index(receiver)
    hit = ((data.edge_index[0] == j) & (data.edge_index[1] == i)).nonzero()
    return float(data.y_pair[hit[0, 0]])


def test_fields_and_shapes():
    _, data = built()
    assert data.x_hist.shape[:2] == (7, FEAT.history_len) and data.edge_index.shape == (2, 16)
    assert data.edge_attr.shape == (16, EDGE_DIM) and data.ego_idx.tolist() == [0]
    for name in ("pos", "vel", "heading", "conf", "y_action", "y_pair", "y_scene", "gt_instance"):
        assert hasattr(data, name)


def test_label_transfer():
    _, data = built()
    assert edge_label(data, "A", "You") == 1.0 and edge_label(data, "You", "A") == 1.0
    assert edge_label(data, "B", "You") == 0.0
    assert edge_label(data, "C", "You") == -1.0  # incomplete future -> ignored
    assert data.y_scene.tolist() == [1.0]
    # Ego: moving (0); A: most specific of moving/turning (3); B..E: no action rows -> -1;
    # F (false positive) -> no_object = 8.
    assert data.y_action.tolist() == [0, 3, -1, -1, -1, -1, 8]
    assert data.gt_instance.tolist() == [0, 1, 2, 3, 4, 5, -1]
    assert data.n_risky_gt.item() == 3 and data.n_risky_covered.item() == 2


def test_batching_ego_offsets():
    _, data = built()
    batch = Batch.from_data_list([data, data])
    assert (batch.ptr[:-1] + batch.ego_idx).tolist() == [0, 7]
    assert batch.is_ego.nonzero().flatten().tolist() == [0, 7]
