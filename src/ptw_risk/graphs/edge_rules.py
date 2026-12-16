"""
edge_rules.py

Which ordered pairs (sender j -> receiver i) get an edge (spec §13.3, builder.yaml):

- radius:           ||p|| < radius_m
- knn:              each receiver gets its k nearest senders
- future_closeness: ||p|| < close_now_m  or  (0 < t* <= T_h and d* <= close_future_m)
- all:              ||p|| <= all_pairs_max_m

with p = p_j - p_i, v = v_j - v_i. Edge index convention (PyTorch Geometric
source -> target): edge_index[0] = sender j, edge_index[1] = receiver i.

Inputs : positions [N, 2] (m), velocities [N, 2] (m/s), ego frame; BuilderConfig
Outputs: edge_index [2, E] long
Used by: build_graph.py
"""
from __future__ import annotations

import torch
from torch import Tensor

from ptw_risk.graphs.config_schema import BuilderConfig
from ptw_risk.graphs.edge_features import closest_approach


def pairwise_relative(pos_m: Tensor, vel_mps: Tensor) -> tuple[Tensor, Tensor]:
    """
    Relative position and velocity of every sender seen from every receiver.

    Returns:
        rel_pos_m [N, N, 2] and rel_vel_mps [N, N, 2], indexed [receiver i, sender j],
        holding p_j - p_i and v_j - v_i.
    """
    return pos_m[None, :, :] - pos_m[:, None, :], vel_mps[None, :, :] - vel_mps[:, None, :]


def off_diagonal(n: int) -> Tensor:
    """[N, N] bool, False on the diagonal (no self edges)."""
    return ~torch.eye(n, dtype=torch.bool)


def mask_to_edge_index(mask: Tensor) -> Tensor:
    """
    Convert a [receiver, sender] bool mask to edge_index [2, E] (row 0 sender, row 1 receiver).
    """
    receivers, senders = mask.nonzero(as_tuple=True)
    return torch.stack([senders, receivers]).long()


def radius_mask(dist_m: Tensor, cfg: BuilderConfig) -> Tensor:
    """[N, N] pairs closer than radius_m."""
    return (dist_m < cfg.radius_m) & off_diagonal(len(dist_m))


def knn_mask(dist_m: Tensor, cfg: BuilderConfig) -> Tensor:
    """[N, N] each receiver row keeps its k nearest senders (k capped at N - 1)."""
    n = len(dist_m)
    k = min(cfg.knn_k, n - 1)
    mask = torch.zeros(n, n, dtype=torch.bool)
    if k <= 0:
        return mask
    masked = dist_m.masked_fill(~off_diagonal(n), float("inf"))
    nearest = masked.topk(k, dim=1, largest=False).indices  # [N, k]
    mask.scatter_(1, nearest, True)
    return mask


def future_closeness_mask(rel_pos_m: Tensor, rel_vel_mps: Tensor, cfg: BuilderConfig, horizon_s: float) -> Tensor:
    """[N, N] pairs close now, or approaching to within close_future_m within the horizon."""
    n = rel_pos_m.shape[0]
    t_star_s, d_star_m = closest_approach(rel_pos_m.reshape(-1, 2), rel_vel_mps.reshape(-1, 2), horizon_s)
    t_star_s, d_star_m = t_star_s.reshape(n, n), d_star_m.reshape(n, n)
    close_now = rel_pos_m.norm(dim=-1) < cfg.close_now_m
    close_future = (t_star_s > 0) & (t_star_s <= horizon_s) & (d_star_m <= cfg.close_future_m)
    return (close_now | close_future) & off_diagonal(n)


def all_mask(dist_m: Tensor, cfg: BuilderConfig) -> Tensor:
    """[N, N] every pair within all_pairs_max_m."""
    return (dist_m <= cfg.all_pairs_max_m) & off_diagonal(len(dist_m))


def ego_mask(dist_m: Tensor, is_ego: Tensor, radius_m: float) -> Tensor:
    """[N, N] pairs between the ego and any agent within radius_m (both directions)."""
    near = dist_m <= radius_m
    return (is_ego[:, None] | is_ego[None, :]) & near & off_diagonal(len(dist_m))


def select_edges(pos_m: Tensor, vel_mps: Tensor, cfg: BuilderConfig, horizon_s: float,
                 is_ego: Tensor | None = None) -> Tensor:
    """
    Edge index of the configured rule.

    Args:
        pos_m:     [N, 2] ego frame, metres.
        vel_mps:   [N, 2] ego frame, m/s.
        cfg:       builder config (edge_rule, thresholds, directed).
        horizon_s: T_h (features.yaml: horizon_s).
        is_ego:    [N] bool, needed when cfg.ego_edge_radius_m is set (ego edges added to the rule's).

    Returns:
        edge_index [2, E] long. With directed = false only sender < receiver is kept
        (one entry per selected pair).
    """
    rel_pos_m, rel_vel_mps = pairwise_relative(pos_m, vel_mps)
    dist_m = rel_pos_m.norm(dim=-1)
    if cfg.edge_rule == "radius":
        mask = radius_mask(dist_m, cfg)
    elif cfg.edge_rule == "knn":
        mask = knn_mask(dist_m, cfg)
    elif cfg.edge_rule == "future_closeness":
        mask = future_closeness_mask(rel_pos_m, rel_vel_mps, cfg, horizon_s)
    else:
        mask = all_mask(dist_m, cfg)
    if cfg.ego_edge_radius_m is not None and is_ego is not None:
        mask = mask | ego_mask(dist_m, is_ego.bool(), cfg.ego_edge_radius_m)
    if not cfg.directed:
        mask = (mask | mask.T).tril(diagonal=-1)  # rows are receivers: keep sender j < receiver i
    return mask_to_edge_index(mask)
