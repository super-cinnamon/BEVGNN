"""
gnn.py

Stack of K attention layers (spec §15, default K = 2).

Inputs : h [N, d], edge_index [2, E], edge_attr [E, edge_dim], conf [N]
Outputs: h [N, d]
Used by: model/risk_model.py
"""
from __future__ import annotations

from torch import Tensor, nn

from ptw_risk.model.config_schema import GnnConfig
from ptw_risk.model.gnn_layer import AttentionSettings, EdgeAttentionLayer, LayerSizes


def layer_settings(cfg: GnnConfig, edge_dim: int) -> tuple[LayerSizes, AttentionSettings]:
    """Split the GNN config into layer sizes and attention settings."""
    sizes = LayerSizes(cfg.hidden_dim, edge_dim, cfg.num_heads, cfg.ffn_mult)
    settings = AttentionSettings(cfg.dropout, cfg.leaky_relu_slope, cfg.conf_bias_scale, cfg.conf_eps)
    return sizes, settings


class Gnn(nn.Module):
    """K stacked EdgeAttentionLayer."""

    def __init__(self, cfg: GnnConfig, edge_dim: int) -> None:
        super().__init__()
        sizes, settings = layer_settings(cfg, edge_dim)
        self.layers = nn.ModuleList([EdgeAttentionLayer(sizes, settings) for _ in range(cfg.num_layers)])

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor, conf: Tensor) -> Tensor:
        """Apply every layer in order; shapes as in the module docstring."""
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, conf)
        return h
