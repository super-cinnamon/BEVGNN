"""
build_graph.py

Assembles the PyTorch Geometric `Data` object of one sample (spec §13.4) from the agents
of the last T samples: history cards, edges of the configured rule and edge features.
Labels are added afterwards by label_transfer.py.

Data fields written here:
    x_hist [N, T, F] float, hist_valid [N, T] bool (extra: which history slots are real),
    pos [N, 2], vel [N, 2], heading [N], conf [N], is_ego [N] bool (extra), track_id [N] long
    (extra), ego_idx (long, [1]), edge_index [2, E] (row 0 sender, row 1 receiver),
    edge_attr [E, 13] (edge_features.EDGE_* layout), scene_token, sample_token.

Batching note: PyG does not offset `ego_idx` when batching (its name has no "index").
In a batch, use `batch.ptr[:-1] + batch.ego_idx` or `batch.is_ego.nonzero()`. The ego is
always node 0 of each graph.

Inputs : list of FrameAgents (oldest first), BuilderConfig, FeaturesConfig, scene token
Outputs: torch_geometric.data.Data
Used by: caching/run_graph_cache.py
"""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from ptw_risk.graphs.config_schema import BuilderConfig, FeaturesConfig
from ptw_risk.graphs.edge_features import edge_features
from ptw_risk.graphs.edge_rules import select_edges
from ptw_risk.graphs.frame_agents import FrameAgents
from ptw_risk.graphs.history import stack_history
from ptw_risk.graphs.lane_relation import lane_relation_onehot


def node_tensors(agents: FrameAgents) -> dict[str, torch.Tensor]:
    """Per-node tensors of the current frame (pos, vel, heading, conf, is_ego, track_id)."""
    return {
        "pos": torch.as_tensor(agents.pos_m, dtype=torch.float32),
        "vel": torch.as_tensor(agents.vel_mps, dtype=torch.float32),
        "heading": torch.as_tensor(agents.yaw_rad, dtype=torch.float32),
        "conf": torch.as_tensor(agents.conf, dtype=torch.float32),
        "is_ego": torch.as_tensor(agents.is_ego, dtype=torch.bool),
        "track_id": torch.as_tensor(agents.track_id, dtype=torch.long),
    }


def build_edges(agents: FrameAgents, nodes: dict[str, torch.Tensor], builder: BuilderConfig,
                features: FeaturesConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Edge index [2, E] of the configured rule and edge features [E, 13].
    """
    edge_index = select_edges(nodes["pos"], nodes["vel"], builder, features.horizon_s, nodes["is_ego"])
    lanes = lane_relation_onehot(agents.road_id, agents.lane_id, agents.lane_known, edge_index.numpy())
    edge_attr = edge_features(nodes["pos"], nodes["vel"], nodes["heading"], nodes["conf"], lanes, edge_index, features)
    return edge_index, edge_attr


def build_graph(frames: list[FrameAgents], builder: BuilderConfig, features: FeaturesConfig,
                scene_token: str) -> Data:
    """
    Graph of the last sample in `frames`.

    Args:
        frames:      FrameAgents of up to T samples, oldest first; the graph is for frames[-1].
        builder:     edge rule config.
        features:    feature config.
        scene_token: scene of the sample.

    Returns:
        Data with the fields listed in the module docstring.
    """
    current = frames[-1]
    x_hist, hist_valid = stack_history(frames, features)
    nodes = node_tensors(current)
    edge_index, edge_attr = build_edges(current, nodes, builder, features)
    ego_rows = np.flatnonzero(current.is_ego)
    return Data(
        x_hist=torch.from_numpy(x_hist), hist_valid=torch.from_numpy(hist_valid),
        edge_index=edge_index, edge_attr=edge_attr,
        ego_idx=torch.tensor([int(ego_rows[0])], dtype=torch.long),
        scene_token=scene_token, sample_token=current.sample_token,
        num_nodes=current.num_agents, **nodes,
    )
