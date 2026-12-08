"""
edge_features.py

Computes the numeric features attached to each directed edge (sender -> receiver)
of a scene graph: distance, closing speed, closest-approach time and distance,
relative position and velocity seen from the receiver, confidence, lane relation.

Formulas (spec §13.3), sender j, receiver i:
    p = p_j - p_i, v = v_j - v_i
    t* = clip(-p.v / |v|^2, 0, T_h), d* = |p + v t*|, closing = -p.v / |p|
    p' = R(-psi_i) p, v' = R(-psi_i) v

Inputs : agent positions, velocities, headings (ego frame, metres, m/s, radians)
Outputs: edge feature matrix [E, 13], normalised as configured in graph/features.yaml
Used by: graphs/build_graph.py, graphs/edge_rules.py
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ptw_risk.graphs.config_schema import FeaturesConfig

EPS = 1e-6

# Column layout of edge_attr [E, 13].
EDGE_DIST, EDGE_CLOSING, EDGE_T_STAR, EDGE_D_STAR = 0, 1, 2, 3
EDGE_REL_POS_X, EDGE_REL_POS_Y, EDGE_REL_VEL_X, EDGE_REL_VEL_Y = 4, 5, 6, 7
EDGE_CONF = 8
EDGE_LANE_SAME, EDGE_LANE_ADJACENT, EDGE_LANE_OTHER, EDGE_LANE_UNKNOWN = 9, 10, 11, 12
EDGE_DIM = 13


def closest_approach(rel_pos_m: Tensor, rel_vel_mps: Tensor, horizon_s: float) -> tuple[Tensor, Tensor]:
    """
    Time and distance of closest approach for pairs moving at constant velocity.

    The distance |p + v t| is smallest at t* = -(p . v) / |v|^2. We clip t* to
    [0, horizon] so that pairs that are separating get t* = 0 (they are closest now).

    Args:
        rel_pos_m:   [E, 2] sender position minus receiver position, metres, ego frame.
        rel_vel_mps: [E, 2] sender velocity minus receiver velocity, m/s, ego frame.
        horizon_s:   look-ahead horizon, seconds (config: graph.features.horizon_s).

    Returns:
        t_star_s: [E] time to closest approach, seconds, in [0, horizon_s].
        d_star_m: [E] distance at closest approach, metres.
    """
    # Dot products needed by the closed-form solution.
    p_dot_v = (rel_pos_m * rel_vel_mps).sum(dim=-1)
    v_dot_v = (rel_vel_mps * rel_vel_mps).sum(dim=-1)

    # Small epsilon avoids division by zero when both agents move identically.
    t_star_s = (-p_dot_v / (v_dot_v + EPS)).clamp(0.0, horizon_s)

    # Position of the sender relative to the receiver at t*.
    d_star_m = (rel_pos_m + rel_vel_mps * t_star_s[:, None]).norm(dim=-1)
    return t_star_s, d_star_m


def closing_speed(rel_pos_m: Tensor, rel_vel_mps: Tensor, eps: float) -> Tensor:
    """
    Rate at which the distance shrinks, -p.v / |p| (m/s, positive = approaching).

    Args:
        rel_pos_m, rel_vel_mps: [E, 2].
        eps: guards |p| = 0.

    Returns:
        [E] m/s.
    """
    return -(rel_pos_m * rel_vel_mps).sum(dim=-1) / (rel_pos_m.norm(dim=-1) + eps)


def rotate_into_receiver(vectors: Tensor, receiver_yaw_rad: Tensor) -> Tensor:
    """
    Express ego-frame vectors [E, 2] in the receiver's heading frame: R(-psi_i) v.

    Args:
        vectors:          [E, 2].
        receiver_yaw_rad: [E] receiver headings, radians.

    Returns:
        [E, 2] (x along the receiver heading, y to its left).
    """
    c, s = torch.cos(receiver_yaw_rad), torch.sin(receiver_yaw_rad)
    x, y = vectors[:, 0], vectors[:, 1]
    return torch.stack([c * x + s * y, -s * x + c * y], dim=-1)


def kinematic_edge_features(pos_m: Tensor, vel_mps: Tensor, yaw_rad: Tensor, edge_index: Tensor,
                            cfg: FeaturesConfig) -> Tensor:
    """
    The 8 kinematic features (columns 0..7), unnormalised.

    Args:
        pos_m [N, 2], vel_mps [N, 2], yaw_rad [N]: ego frame.
        edge_index: [2, E] (row 0 sender j, row 1 receiver i).
        cfg: features config (horizon, eps).

    Returns:
        [E, 8]: dist_m, closing_mps, t_star_s, d_star_m, p'_x, p'_y, v'_x, v'_y.
    """
    j, i = edge_index
    rel_pos_m, rel_vel_mps = pos_m[j] - pos_m[i], vel_mps[j] - vel_mps[i]
    t_star_s, d_star_m = closest_approach(rel_pos_m, rel_vel_mps, cfg.horizon_s)
    return torch.cat([
        rel_pos_m.norm(dim=-1, keepdim=True),
        closing_speed(rel_pos_m, rel_vel_mps, cfg.eps)[:, None],
        t_star_s[:, None],
        d_star_m[:, None],
        rotate_into_receiver(rel_pos_m, yaw_rad[i]),
        rotate_into_receiver(rel_vel_mps, yaw_rad[i]),
    ], dim=-1)


def normalise_kinematics(features: Tensor, cfg: FeaturesConfig) -> Tensor:
    """
    Divide kinematic columns by the node-state constants (positions by pos_m, speeds by
    vel_mps, t* by the horizon), so that edge and node features share scales.
    """
    scale = torch.tensor([
        cfg.norm.pos_m, cfg.norm.vel_mps, cfg.horizon_s, cfg.norm.pos_m,
        cfg.norm.pos_m, cfg.norm.pos_m, cfg.norm.vel_mps, cfg.norm.vel_mps,
    ], dtype=features.dtype)
    return features / scale


def edge_features(pos_m: Tensor, vel_mps: Tensor, yaw_rad: Tensor, conf: Tensor, lane_onehot: np.ndarray,
                  edge_index: Tensor, cfg: FeaturesConfig) -> Tensor:
    """
    Full edge feature matrix (layout: EDGE_* constants).

    Args:
        pos_m [N, 2], vel_mps [N, 2], yaw_rad [N], conf [N]: node quantities, ego frame.
        lane_onehot: [E, 4] from lane_relation.lane_relation_onehot.
        edge_index:  [2, E].
        cfg:         features config.

    Returns:
        edge_attr [E, 13] float32.
    """
    kin = kinematic_edge_features(pos_m, vel_mps, yaw_rad, edge_index, cfg)
    if cfg.normalise_edges:
        kin = normalise_kinematics(kin, cfg)
    j, i = edge_index
    conf_product = (conf[j] * conf[i])[:, None]
    return torch.cat([kin, conf_product, torch.as_tensor(lane_onehot, dtype=kin.dtype)], dim=-1).float()
