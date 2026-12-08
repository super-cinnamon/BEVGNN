"""
heads.py

Prediction heads (spec §15):
- node head: action logits per node;
- edge head: MLP on [h_i; h_j; e_ji] -> pair-risk logit per directed edge (j sender, i receiver);
- scene risk: max pair logit over edges into the ego, with the culprit sender index.

Inputs : node embeddings h [N, d], edge_index [2, E], edge_attr [E, edge_dim], is_ego [N], batch [N]
Outputs: node logits [N, C], pair logits [E], scene logits [B], culprit node indices [B]
Used by: model/risk_model.py
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


def mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """Two-layer MLP with ReLU."""
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))


class NodeHead(nn.Module):
    """Action logits per node."""

    def __init__(self, hidden_dim: int, head_hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = mlp(hidden_dim, head_hidden_dim, num_classes)

    def forward(self, h: Tensor) -> Tensor:
        """h [N, d] -> logits [N, C]."""
        return self.net(h)


class EdgeHead(nn.Module):
    """Pair-risk logit per directed edge from [h_i; h_j; e_ji]."""

    def __init__(self, hidden_dim: int, edge_dim: int, head_hidden_dim: int) -> None:
        super().__init__()
        self.net = mlp(2 * hidden_dim + edge_dim, head_hidden_dim, 1)

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        """
        Args:
            h:          [N, d].
            edge_index: [2, E], row 0 = sender j, row 1 = receiver i.
            edge_attr:  [E, edge_dim].

        Returns:
            [E] pair logits.
        """
        sender, receiver = edge_index
        return self.net(torch.cat([h[receiver], h[sender], edge_attr], dim=-1)).squeeze(-1)


def scene_risk(pair_logits: Tensor, edge_index: Tensor, is_ego: Tensor, batch: Tensor,
               num_graphs: int, empty_logit: float) -> tuple[Tensor, Tensor]:
    """
    Scene risk = max pair logit over edges whose receiver is the ego (spec §15).

    Args:
        pair_logits: [E] pair logits.
        edge_index:  [2, E] (sender, receiver), batched node indices.
        is_ego:      [N] bool.
        batch:       [N] graph index of each node.
        num_graphs:  B.
        empty_logit: scene logit for graphs without any edge into the ego (config).

    Returns:
        scene_logit: [B].
        culprit:     [B] batched node index of the sender attaining the max, -1 if none.
    """
    sender, receiver = edge_index
    into_ego = is_ego[receiver]
    graph_of_edge = batch[receiver][into_ego]
    logits = pair_logits[into_ego]
    scene_logit = pair_logits.new_full((num_graphs,), float("-inf"))
    scene_logit = scene_logit.scatter_reduce(0, graph_of_edge, logits, reduce="amax")
    culprit = culprit_senders(logits, sender[into_ego], graph_of_edge, scene_logit)
    has_edge = torch.isfinite(scene_logit)
    scene_logit = torch.where(has_edge, scene_logit, torch.full_like(scene_logit, empty_logit))
    return scene_logit, culprit


def culprit_senders(logits: Tensor, senders: Tensor, graph_of_edge: Tensor, max_logit: Tensor) -> Tensor:
    """
    Sender index of the max edge per graph (smallest index on ties), -1 for graphs without edges.

    Args:
        logits:        [E_ego] logits of edges into the ego.
        senders:       [E_ego] sender node indices.
        graph_of_edge: [E_ego] graph index.
        max_logit:     [B] per-graph max (-inf where no edge).

    Returns:
        [B] long.
    """
    is_max = logits == max_logit[graph_of_edge]
    big = torch.iinfo(torch.long).max
    candidates = torch.where(is_max, senders, torch.full_like(senders, big))
    culprit = torch.full_like(max_logit, big, dtype=torch.long)
    culprit = culprit.scatter_reduce(0, graph_of_edge, candidates, reduce="amin")
    return torch.where(culprit == big, torch.full_like(culprit, -1), culprit)


def ego_mask_from_index(ego_idx: Tensor, ptr: Tensor, num_nodes: int) -> Tensor:
    """
    Bool mask [N] of ego nodes from per-graph ego indices (local) and the batch pointer.

    Used when a batch has no `is_ego` field. ptr: [B + 1] cumulative node counts.
    """
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=ego_idx.device)
    mask[ego_idx.view(-1) + ptr[:-1]] = True
    return mask
