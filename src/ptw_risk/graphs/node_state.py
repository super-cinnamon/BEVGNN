"""
node_state.py

Normalised kinematic state of each node (spec §13.1):
    (x/50, y/50, vx/30, vy/30, cos psi, sin psi, w/5, l/10)
with the constants from configs/graph/features.yaml (norm).

Inputs : positions [N, 2] (m), velocities [N, 2] (m/s), yaw [N] (rad), sizes [N, 2] (w, l, m); ego frame
Outputs: state [N, 8]
Used by: node_input.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.graphs.config_schema import NormConfig

STATE_DIM = 8


def node_state(pos_m: np.ndarray, vel_mps: np.ndarray, yaw_rad: np.ndarray, size_wl_m: np.ndarray,
               norm: NormConfig) -> np.ndarray:
    """
    Normalised node state.

    Args:
        pos_m:     [N, 2] ego frame, metres.
        vel_mps:   [N, 2] ego frame, m/s.
        yaw_rad:   [N] heading, radians.
        size_wl_m: [N, 2] (width, length), metres.
        norm:      normalisation constants.

    Returns:
        [N, 8] float32.
    """
    return np.concatenate([
        pos_m / norm.pos_m,
        vel_mps / norm.vel_mps,
        np.cos(yaw_rad)[:, None],
        np.sin(yaw_rad)[:, None],
        size_wl_m[:, :1] / norm.width_m,
        size_wl_m[:, 1:2] / norm.length_m,
    ], axis=1).astype(np.float32)
