"""
label_transfer.py

Transfers ground-truth labels onto a built graph through the query <-> ground-truth match
(spec §13.2):

- y_action [N] long: matched nodes inherit their instance's action id; false positives get
  the extra class "no_object" (= number of actions); nodes without an action label get -1
  (ignored). If an instance has several action rows, the highest action_id (the most
  specific, given the list order in dataset/labels.yaml) is used.
- y_pair [E] float: edges inherit `y_conflict` of the matched ground-truth (sender,
  receiver) pair; edges touching a false positive get 0 (risk 0); pairs with no label row
  (beyond the pair radius) get 0; pairs whose future is shorter than the horizon get -1.
- y_scene [1] float: 1 if any complete ground-truth pair into the ego is a conflict.
- gt_instance [N] long: scene instance index of the matched instance, -1 for false positives.
- n_risky_gt / n_risky_covered [1] long: risky ground-truth pairs in the sample and how many
  received an edge (graph recall, spec §14, §17). `missed_risky_pairs` lists the misses.

Inputs : Data from build_graph.py, FrameAgents of the sample, SampleLabels
Outputs: the same Data with label fields added
Used by: caching/run_graph_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.graphs.frame_agents import FrameAgents

log = get_logger(__name__)

IGNORE = -1


@dataclass
class SampleLabels:
    """
    Ground-truth labels of one sample.

    Attributes:
        pairs:          pair_label rows of the sample (common.schemas.PAIR_LABEL_COLUMNS).
        actions:        action rows of the sample (common.schemas.ACTION_COLUMNS).
        ego_token:      instance token of the ego.
        instance_index: instance token -> integer index within the scene.
        n_actions:      number of action classes (no_object = n_actions).
    """

    pairs: pd.DataFrame
    actions: pd.DataFrame
    ego_token: str
    instance_index: dict[str, int]
    n_actions: int


def node_tokens(agents: FrameAgents, ego_token: str) -> np.ndarray:
    """[N] object: ground-truth token per node ("" for false positives), ego token for the ego."""
    return np.where(agents.is_ego, ego_token, agents.gt_token).astype(object)


def action_targets(tokens: np.ndarray, labels: SampleLabels) -> np.ndarray:
    """[N] long action target per node (see module docstring)."""
    best = labels.actions.groupby("instance_token")["action_id"].max().to_dict()
    targets = np.full(len(tokens), IGNORE, dtype=np.int64)
    for row, token in enumerate(tokens):
        if token == "":
            targets[row] = labels.n_actions
        elif token in best:
            targets[row] = int(best[token])
    return targets


def pair_lookup(pairs: pd.DataFrame) -> dict[tuple[str, str], float]:
    """(sender, receiver) -> y_conflict as 0/1, or IGNORE when the future is incomplete."""
    values = np.where(pairs["future_complete"].to_numpy(bool), pairs["y_conflict"].to_numpy(float), IGNORE)
    return dict(zip(zip(pairs["sender_instance"], pairs["receiver_instance"]), values))


def pair_targets(tokens: np.ndarray, edge_index: np.ndarray, labels: SampleLabels) -> np.ndarray:
    """[E] float pair target per edge (see module docstring)."""
    lookup = pair_lookup(labels.pairs)
    targets = np.zeros(edge_index.shape[1], dtype=np.float32)
    for e, (j, i) in enumerate(edge_index.T):
        if tokens[j] == "" or tokens[i] == "":
            continue
        targets[e] = lookup.get((tokens[j], tokens[i]), 0.0)
    return targets


def risky_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Complete ground-truth pairs labelled as conflicts."""
    return pairs[pairs["future_complete"].astype(bool) & pairs["y_conflict"].astype(bool)]


def scene_target(labels: SampleLabels) -> float:
    """1.0 if any risky pair has the ego as receiver, else 0.0."""
    return float((risky_pairs(labels.pairs)["receiver_instance"] == labels.ego_token).any())


def missed_risky_pairs(tokens: np.ndarray, edge_index: np.ndarray, pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Risky ground-truth pairs that received no edge (undetected agent or rule miss).

    Args:
        tokens:     [N] node tokens.
        edge_index: [2, E].
        pairs:      pair_label rows of the sample.

    Returns:
        Subset of the risky rows not covered by any edge.
    """
    covered = {(tokens[j], tokens[i]) for j, i in edge_index.T}
    risky = risky_pairs(pairs)
    hit = [(s, r) in covered for s, r in zip(risky["sender_instance"], risky["receiver_instance"])]
    return risky[~np.asarray(hit, dtype=bool)] if len(risky) else risky


def attach_labels(data: Data, agents: FrameAgents, labels: SampleLabels) -> Data:
    """
    Add y_action, y_pair, y_scene, gt_instance, n_risky_gt, n_risky_covered to `data`.

    Args:
        data:   graph from build_graph.py (same node order as `agents`).
        agents: FrameAgents of the sample.
        labels: ground truth of the sample.

    Returns:
        `data`, modified in place and returned for chaining.
    """
    tokens = node_tokens(agents, labels.ego_token)
    edge_index = data.edge_index.numpy()
    missed = missed_risky_pairs(tokens, edge_index, labels.pairs)
    n_risky = len(risky_pairs(labels.pairs))
    data.y_action = torch.from_numpy(action_targets(tokens, labels))
    data.y_pair = torch.from_numpy(pair_targets(tokens, edge_index, labels))
    data.y_scene = torch.tensor([scene_target(labels)])
    data.gt_instance = torch.tensor([labels.instance_index.get(t, IGNORE) for t in tokens], dtype=torch.long)
    data.n_risky_gt = torch.tensor([n_risky])
    data.n_risky_covered = torch.tensor([n_risky - len(missed)])
    if len(missed):
        log.debug("sample %s: %d risky pairs without an edge", data.sample_token, len(missed))
    return data
