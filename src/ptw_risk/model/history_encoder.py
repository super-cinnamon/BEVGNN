"""
history_encoder.py

Encodes each node's short feature history into one embedding: a per-time-step MLP followed
by a GRU over time (spec §15).

Inputs : x_hist [N, T, F] node cards over the last T frames (oldest first)
Outputs: h [N, d] node embeddings
Used by: model/risk_model.py
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class HistoryEncoder(nn.Module):
    """MLP per time step, then GRU over time; returns the last GRU hidden state."""

    def __init__(self, in_dim: int, mlp_hidden_dim: int, out_dim: int, gru_layers: int) -> None:
        """
        Args:
            in_dim:         F, node-card size.
            mlp_hidden_dim: width of the per-step MLP.
            out_dim:        d, embedding size.
            gru_layers:     number of stacked GRU layers.
        """
        super().__init__()
        self.step_mlp = nn.Sequential(nn.Linear(in_dim, mlp_hidden_dim), nn.ReLU(),
                                      nn.Linear(mlp_hidden_dim, out_dim), nn.ReLU())
        self.gru = nn.GRU(out_dim, out_dim, num_layers=gru_layers, batch_first=True)

    def forward(self, x_hist: Tensor) -> Tensor:
        """
        Args:
            x_hist: [N, T, F].

        Returns:
            h: [N, d], the top GRU layer's hidden state after the newest frame.
        """
        steps = self.step_mlp(x_hist)        # [N, T, d]
        if steps.shape[0] == 0:              # cuDNN / GRU reject empty batches
            return steps.new_zeros((0, steps.shape[-1]))
        _, hidden = self.gru(steps)          # hidden: [layers, N, d]
        return hidden[-1]
