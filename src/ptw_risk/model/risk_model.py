"""
risk_model.py

The full risk model (spec §15): history encoder -> K-layer GNN -> node / edge / scene heads.

forward(data) returns a dict:
    node_logits [N, C], pair_logits [E], scene_logit [B], culprit [B] (batched node index
    or -1), node_emb [N, d].

Inputs : PyG Data / Batch with x_hist [N, T, F], edge_index [2, E], edge_attr [E, 13],
         conf [N], is_ego [N] (or ego_idx), batch / ptr when batched; pos, heading for the
         categorical-edge baseline; pos, vel for the physics prior (physics_prior.py)
Outputs: dict of tensors (above)
Used by: training/, evaluation/
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ptw_risk.model.baselines import categorical_edge_attr, categorical_edge_dim
from ptw_risk.model.config_schema import GnnConfig, HeadsConfig
from ptw_risk.model.gnn import Gnn
from ptw_risk.model.heads import EdgeHead, NodeHead, ego_mask_from_index, scene_risk
from ptw_risk.model.history_encoder import HistoryEncoder
from ptw_risk.model.physics_prior import PhysicsPrior, combine_with_prior


@dataclass(frozen=True)
class ModelDims:
    """Data-dependent sizes: node-card size F, edge-feature size, number of node classes."""

    node_feat_dim: int
    edge_dim: int
    num_classes: int


class RiskModel(nn.Module):
    """History encoder + GNN + heads."""

    def __init__(self, gnn_cfg: GnnConfig, heads_cfg: HeadsConfig, dims: ModelDims) -> None:
        super().__init__()
        self.gnn_cfg, self.heads_cfg = gnn_cfg, heads_cfg
        edge_dim = categorical_edge_dim(gnn_cfg.categorical_edges) if gnn_cfg.categorical_edges.enabled else dims.edge_dim
        d = gnn_cfg.hidden_dim
        self.history_encoder = HistoryEncoder(dims.node_feat_dim, gnn_cfg.history.mlp_hidden_dim, d,
                                              gnn_cfg.history.gru_layers)
        self.gnn = Gnn(gnn_cfg, edge_dim)
        self.node_head = NodeHead(d, heads_cfg.node_hidden_dim, dims.num_classes)
        self.edge_head = EdgeHead(d, edge_dim, heads_cfg.edge_hidden_dim)
        # Pairs with the ego follow other cues than agent-agent pairs (the rider closing in on
        # traffic ahead); with separate_ego_head they are scored by their own head.
        self.ego_edge_head = EdgeHead(d, edge_dim, heads_cfg.edge_hidden_dim) if heads_cfg.separate_ego_head else None
        self.prior = PhysicsPrior(heads_cfg.prior_horizon_s) if heads_cfg.physics_prior != "none" else None

    def forward(self, data) -> dict[str, Tensor]:
        """Run the model on a PyG Data or Batch; see module docstring for outputs."""
        edge_attr = self.edge_features(data)
        h = self.history_encoder(data.x_hist)                              # [N, d]
        h = self.message_passing(h, data.edge_index, edge_attr, data.conf)
        pair_logits = self.edge_head(h, data.edge_index, edge_attr)        # [E]
        if self.ego_edge_head is not None:
            is_ego = ego_mask(data)
            ego_edge = is_ego[data.edge_index[0]] | is_ego[data.edge_index[1]]
            pair_logits = torch.where(ego_edge, self.ego_edge_head(h, data.edge_index, edge_attr), pair_logits)
        if self.prior is not None:
            pair_logits = self.apply_prior(data, pair_logits)
        batch, num_graphs = batch_vector(data)
        scene_logit, culprit = scene_risk(pair_logits, data.edge_index, ego_mask(data), batch,
                                          num_graphs, self.heads_cfg.no_edge_scene_logit)
        return {"node_logits": self.node_head(h), "pair_logits": pair_logits,
                "scene_logit": scene_logit, "culprit": culprit, "node_emb": h}

    def apply_prior(self, data, pair_logits: Tensor) -> Tensor:
        """Prior + bounded correction on the configured edges (all, or those touching the ego)."""
        prior = self.prior(data.pos, data.vel, data.edge_index)
        combined = combine_with_prior(prior, pair_logits, self.heads_cfg.prior_max_correction)
        if self.heads_cfg.physics_prior == "all":
            return combined
        is_ego = ego_mask(data)
        ego_edge = is_ego[data.edge_index[0]] | is_ego[data.edge_index[1]]
        return torch.where(ego_edge, combined, pair_logits)

    def edge_features(self, data) -> Tensor:
        """Continuous edge features, or categorical ones for the roadscene2vec baseline."""
        if self.gnn_cfg.categorical_edges.enabled:
            return categorical_edge_attr(data.pos, data.heading, data.edge_index, self.gnn_cfg.categorical_edges)
        return data.edge_attr

    def message_passing(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor, conf: Tensor) -> Tensor:
        """GNN on the graph's edges, or on no edges for the no-edge baseline."""
        if not self.gnn_cfg.message_passing:
            empty = edge_index[:, :0]
            return self.gnn(h, empty, edge_attr[:0], conf)
        return self.gnn(h, edge_index, edge_attr, conf)


def batch_vector(data) -> tuple[Tensor, int]:
    """[N] graph index per node and the number of graphs, for Data or Batch."""
    batch = getattr(data, "batch", None)
    if batch is None:
        return torch.zeros(data.num_nodes, dtype=torch.long, device=data.x_hist.device), 1
    return batch, int(data.num_graphs)


def ego_mask(data) -> Tensor:
    """[N] bool ego mask: `is_ego` if stored, else rebuilt from `ego_idx` (+ `ptr` when batched)."""
    is_ego = getattr(data, "is_ego", None)
    if is_ego is not None:
        return is_ego.bool().view(-1)
    ptr = getattr(data, "ptr", None)
    if ptr is None:
        ptr = torch.tensor([0, data.num_nodes], device=data.x_hist.device)
    return ego_mask_from_index(torch.as_tensor(data.ego_idx, device=ptr.device), ptr, data.num_nodes)


def build_risk_model(gnn_cfg: GnnConfig, heads_cfg: HeadsConfig, sample) -> RiskModel:
    """
    Build a RiskModel whose input sizes are read from one example graph.

    Args:
        gnn_cfg, heads_cfg: model configs.
        sample: one PyG Data (x_hist [N, T, F], edge_attr [E, edge_dim]).

    Returns:
        RiskModel; num_classes = len(dataset/labels.yaml actions) + 1 ("no object").
    """
    from ptw_risk.common.dataset_config import load_action_names

    dims = ModelDims(int(sample.x_hist.shape[-1]), int(sample.edge_attr.shape[-1]), len(load_action_names()) + 1)
    return RiskModel(gnn_cfg, heads_cfg, dims)
