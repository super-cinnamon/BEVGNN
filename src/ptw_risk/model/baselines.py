"""
baselines.py

Baselines for the Stage 3 ablations (spec §15):
- no-edge baseline: no message passing (`GnnConfig.message_passing = false`); pairs are still
  scored by the edge head from the two node embeddings and the edge features;
- categorical-edge baseline in the style of roadscene2vec (Malawade et al., 2022): each edge
  carries only a one-hot distance bin and a one-hot direction sector instead of the 13
  continuous features.

Inputs : PyG data (pos [N, 2] ego frame metres, heading [N] rad, edge_index [2, E])
Outputs: categorical edge attributes [E, n_bins + 1 + n_sectors]; config variants
Used by: model/risk_model.py, training/stage3_train.py
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import Tensor

from ptw_risk.model.config_schema import CategoricalEdgesConfig, GnnConfig


def no_edge_config(cfg: GnnConfig) -> GnnConfig:
    """Copy of the GNN config with message passing disabled."""
    return dataclasses.replace(cfg, message_passing=False)


def categorical_edge_dim(cfg: CategoricalEdgesConfig) -> int:
    """Size of the categorical edge vector: distance bins (+1 'beyond') + direction sectors."""
    return len(cfg.distance_bins_m) + 1 + cfg.direction_sectors


def relative_position_receiver_frame(pos: Tensor, heading: Tensor, edge_index: Tensor) -> Tensor:
    """
    Sender position relative to the receiver, rotated into the receiver's heading frame (spec §13.3).

    Args:
        pos:        [N, 2] ego-frame positions, metres.
        heading:    [N] headings, radians.
        edge_index: [2, E] (sender j, receiver i).

    Returns:
        [E, 2] p' = R(-psi_i) (p_j - p_i), metres.
    """
    sender, receiver = edge_index
    rel = pos[sender] - pos[receiver]
    cos, sin = torch.cos(heading[receiver]), torch.sin(heading[receiver])
    return torch.stack([cos * rel[:, 0] + sin * rel[:, 1], -sin * rel[:, 0] + cos * rel[:, 1]], dim=-1)


def categorical_edge_attr(pos: Tensor, heading: Tensor, edge_index: Tensor, cfg: CategoricalEdgesConfig) -> Tensor:
    """
    One-hot (distance bin, direction sector) per edge.

    Direction sectors are centred on the receiver's heading: with 4 sectors, sector 0 is
    front (|bearing| < 45 deg), then left, rear, right (counter-clockwise).

    Returns:
        [E, categorical_edge_dim(cfg)] float.
    """
    rel = relative_position_receiver_frame(pos, heading, edge_index)
    bins = torch.tensor(cfg.distance_bins_m, dtype=rel.dtype, device=rel.device)
    dist_bin = torch.bucketize(rel.norm(dim=-1), bins)                    # [E] in 0..n_bins
    sector_width = 2 * np.pi / cfg.direction_sectors
    bearing = torch.atan2(rel[:, 1], rel[:, 0]) + sector_width / 2
    sector = torch.remainder(torch.floor(bearing / sector_width), cfg.direction_sectors).long()
    n_dist = len(cfg.distance_bins_m) + 1
    one_dist = torch.nn.functional.one_hot(dist_bin, n_dist)
    one_dir = torch.nn.functional.one_hot(sector, cfg.direction_sectors)
    return torch.cat([one_dist, one_dir], dim=-1).to(pos.dtype)
