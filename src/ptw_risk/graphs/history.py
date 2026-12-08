"""
history.py

Stacks the last T frames of each current node into [N, T, F] (spec §13.1). Past frames are
re-expressed in the current ego frame first, so a node's positions over time live in one
frame. Nodes are linked across frames by track id (the ego by its reserved id). Slots with
no observation (untracked nodes, young tracks, missed frames) are zero and flagged invalid.
The current frame is the last slot.

Inputs : FrameAgents of the last <= T samples, oldest first (each in its own ego frame)
Outputs: x_hist [N, T, F] float32, hist_valid [N, T] bool
Used by: build_graph.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.graphs.config_schema import FeaturesConfig
from ptw_risk.graphs.frame_agents import FrameAgents, reexpress
from ptw_risk.graphs.node_input import node_cards


def rows_by_track(agents: FrameAgents) -> dict[int, int]:
    """Track id -> row for agents with a track (ego included, untracked -1 excluded)."""
    return {int(t): row for row, t in enumerate(agents.track_id) if t != -1}


def stack_history(frames: list[FrameAgents], cfg: FeaturesConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    History tensor of the nodes of the last frame.

    Args:
        frames: up to T FrameAgents, oldest first; frames[-1] is the current sample.
        cfg:    features config (history_len T).

    Returns:
        x_hist:     [N, T, F] float32, N = agents of frames[-1].
        hist_valid: [N, T] bool.
    """
    current = frames[-1]
    frames = frames[-cfg.history_len:]
    n_agents, t_len = current.num_agents, cfg.history_len
    cur_cards = node_cards(current, cfg)  # [N, F]
    x_hist = np.zeros((n_agents, t_len, cur_cards.shape[1]), np.float32)
    hist_valid = np.zeros((n_agents, t_len), bool)
    x_hist[:, -1], hist_valid[:, -1] = cur_cards, True
    cur_rows = rows_by_track(current)
    offset = t_len - len(frames)
    for slot, past in enumerate(frames[:-1]):
        fill_slot(x_hist, hist_valid, offset + slot, (past, current, cur_rows), cfg)
    return x_hist, hist_valid


def fill_slot(x_hist: np.ndarray, hist_valid: np.ndarray, slot: int,
              frames: tuple[FrameAgents, FrameAgents, dict[int, int]], cfg: FeaturesConfig) -> None:
    """
    Write one past frame into its time slot (in place).

    Args:
        x_hist, hist_valid: arrays being filled ([N, T, F], [N, T]).
        slot:   time index of this past frame.
        frames: (past agents, current agents, current track id -> row).
        cfg:    features config.
    """
    past, current, cur_rows = frames
    past_rows = rows_by_track(past)
    shared = sorted(set(past_rows) & set(cur_rows))
    if not shared:
        return
    past_cards = node_cards(reexpress(past, current.pose_global_from_ego), cfg)
    for track_id in shared:
        x_hist[cur_rows[track_id], slot] = past_cards[past_rows[track_id]]
        hist_valid[cur_rows[track_id], slot] = True
