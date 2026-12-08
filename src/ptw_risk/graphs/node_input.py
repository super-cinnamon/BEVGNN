"""
node_input.py

The node "card" fed to the history encoder (spec §13.1):
    [query vector (D, optional); state (8); class probs (C); confidence (1);
     map probs (M); has_history (1); is_ego (1)]
The query block is dropped when features.use_query_vectors is false (ablation, spec §16).

Inputs : FrameAgents (ego frame of the current sample), FeaturesConfig
Outputs: cards [N, F] float32
Used by: history.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.graphs.config_schema import FeaturesConfig
from ptw_risk.graphs.frame_agents import FrameAgents
from ptw_risk.graphs.node_state import STATE_DIM, node_state


def card_dim(query_dim: int, n_classes: int, n_map: int, use_query_vectors: bool) -> int:
    """
    Card size F.

    Example:
        D = 256, C = 8, M = 6 with queries -> 256 + 8 + 8 + 1 + 6 + 2 = 281.
    """
    return (query_dim if use_query_vectors else 0) + STATE_DIM + n_classes + 1 + n_map + 2


def node_cards(agents: FrameAgents, cfg: FeaturesConfig) -> np.ndarray:
    """
    Cards of all agents of a frame.

    Args:
        agents: agents expressed in the frame the graph is built in.
        cfg:    features config.

    Returns:
        [N, F] float32.
    """
    blocks = [
        node_state(agents.pos_m, agents.vel_mps, agents.yaw_rad, agents.size_wl_m, cfg.norm),
        agents.class_probs,
        agents.conf[:, None],
        agents.map_probs,
        agents.has_history[:, None],
        agents.is_ego[:, None],
    ]
    if cfg.use_query_vectors:
        blocks.insert(0, agents.query)
    return np.concatenate([np.asarray(b, np.float32) for b in blocks], axis=1)
