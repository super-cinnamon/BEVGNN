"""
reference_scene.py

The hand-checked reference scene of spec §21: seven agents in the ego frame (metres, m/s).
"You" is the ego, driving forward at 10 m/s. All numbers below were solved for so that,
with configs/graph/builder.yaml defaults and horizon T_h = 5 s:

Closest approach relative to You (sender = agent, receiver = You):
    Car A  p = (30, -15),     v = (-10, 5)     -> t* = 3.00 s, d* = 0.00 m (collision course)
    Moto B p = (16, 2),       v = (-6, 0)      -> t* = 2.67 s, d* = 2.00 m
    Ped C  p = (20.74, 5.57), v = (-10, -1.2)  -> t* = 2.11 s, d* = 3.06 m
    Bike F p = (-10, 3),      v = (-5, 0)      -> p.v = 50 > 0, separating, t* = 0

Pair distances (m) and closest approach (t* s, d* m), unordered:
    You-A 33.54 (3.00, 0.00)   You-B 16.12 (2.67, 2.00)   You-C 21.47 (2.11, 3.06)
    You-D  6.40 (1.00, 4.77)   You-E 40.05 (0, 40.05)     You-F 10.44 (0, 10.44)
    A-B   22.02 (3.44, 0.31)   A-C   22.56 (3.32, 9.26)   A-D   31.40 (4.35, 0.37)
    A-E   71.20                A-F   43.86 (5.00, 16.55)  B-C    5.93 (1.33, 2.06)
    B-D   11.18 (4.93, 5.85)   B-E   56.14                B-F   26.02 (5.00, 21.02)
    C-D   15.82 (2.53, 3.41)   C-E   61.21                C-F   30.85 (5.00, 6.69)
    D-E   45.40 (0, 45.40)     D-F   15.03 (0, 15.03)     E-F   30.41 (0, 30.41)

Directed edge counts (both directions of each selected pair):
    radius 20 m:      You-B, You-D, You-F, B-C, B-D, C-D, D-F             -> 7 pairs = 14
    k-NN, k = 2:      7 receivers x 2 senders                              -> 14
    future closeness: You-A, You-B, You-C, You-D (now < 8 m), A-B, A-D, B-C, C-D -> 8 pairs = 16
    all within 50 m:  21 pairs minus A-E, B-E, C-E (> 50 m)                -> 18 pairs = 36
"""
from __future__ import annotations

import numpy as np

AGENT_NAMES = ["You", "A", "B", "C", "D", "E", "F"]

POSITIONS_M = np.array([
    [0.0, 0.0],      # You (ego)
    [30.0, -15.0],   # Car A, crossing from the right
    [16.0, 2.0],     # Moto B, slower, ahead
    [20.74, 5.57],   # Ped C, stepping out from the left
    [5.0, 4.0],      # D
    [-40.0, -2.0],   # E, far behind
    [-10.0, 3.0],    # Bike F, behind, slower (separating)
])

VELOCITIES_MPS = np.array([
    [10.0, 0.0],
    [0.0, 5.0],
    [4.0, 0.0],
    [0.0, -1.2],
    [5.8, 0.7],
    [2.8, 4.8],
    [5.0, 0.0],
])

# Headings follow the velocity direction.
HEADINGS_RAD = np.arctan2(VELOCITIES_MPS[:, 1], VELOCITIES_MPS[:, 0])

EXPECTED_CLOSEST_APPROACH = {"A": (3.00, 0.00), "B": (2.67, 2.00), "C": (2.11, 3.06)}
EXPECTED_EDGE_COUNTS = {"radius": 14, "knn": 14, "future_closeness": 16, "all": 36}


def make_frame_agents(pos_m: np.ndarray, vel_mps: np.ndarray, yaw_rad: np.ndarray, *, sample_token: str = "s0",
                      pose: np.ndarray | None = None, track_id: np.ndarray | None = None, query_dim: int = 4,
                      n_classes: int = 3, n_map: int = 2):
    """FrameAgents with row 0 as the ego and simple placeholder appearance features."""
    from ptw_risk.graphs.frame_agents import FrameAgents

    n = len(pos_m)
    is_ego = np.zeros(n, bool)
    is_ego[0] = True
    return FrameAgents(
        sample_token=sample_token, pose_global_from_ego=np.eye(4) if pose is None else pose,
        track_id=np.r_[-2, np.arange(1, n)] if track_id is None else track_id,
        pos_m=np.asarray(pos_m, float), vel_mps=np.asarray(vel_mps, float), yaw_rad=np.asarray(yaw_rad, float),
        size_wl_m=np.tile([1.0, 2.0], (n, 1)), query=np.ones((n, query_dim), np.float32),
        class_probs=np.full((n, n_classes), 0.5, np.float32), conf=np.ones(n), map_probs=np.zeros((n, n_map), np.float32),
        has_history=np.zeros(n, bool), is_ego=is_ego, gt_token=np.array([""] + [f"g{k}" for k in range(1, n)], object),
        road_id=np.full(n, -1), lane_id=np.zeros(n, int), lane_known=np.zeros(n, bool),
    )


def reference_frame_agents():
    """The reference scene as FrameAgents (identity pose)."""
    return make_frame_agents(POSITIONS_M, VELOCITIES_MPS, HEADINGS_RAD)
