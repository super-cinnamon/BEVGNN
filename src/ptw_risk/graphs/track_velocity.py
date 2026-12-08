"""
track_velocity.py

Velocity of tracked agents from their track history, with a constant-velocity Kalman
filter in metric (global) space (spec §13.1). Sets `has_history` once a track has at least
`kalman.min_observations` observations; untracked detections keep the perception velocity.

State x = (px, py, vx, vy); process model x' = F x with white acceleration noise; we
measure (px, py). Standard discrete CV model, e.g. Bar-Shalom et al., "Estimation with
Applications to Tracking and Navigation", §6.3.2.

Inputs : list of FrameAgents of one scene in time order (each in its own ego frame)
Outputs: the same list with vel_mps / has_history updated for tracked agents
Used by: caching/run_graph_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ptw_risk.common.geometry.frames import invert_pose
from ptw_risk.graphs.config_schema import KalmanConfig
from ptw_risk.graphs.frame_agents import FrameAgents


@dataclass
class KalmanState:
    """Mean [4] (px, py, vx, vy; global frame) and covariance [4, 4] of one track."""

    mean: np.ndarray
    cov: np.ndarray
    n_obs: int


def cv_matrices(cfg: KalmanConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Transition F [4, 4], process noise Q [4, 4], measurement H [2, 4], measurement noise R [2, 2].
    """
    dt = cfg.dt_s
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[0.5 * dt * dt, 0.0], [0.0, 0.5 * dt * dt], [dt, 0.0], [0.0, dt]])
    Q = (cfg.accel_noise_mps2 ** 2) * G @ G.T
    H = np.eye(2, 4)
    R = (cfg.meas_noise_m ** 2) * np.eye(2)
    return F, Q, H, R


def kalman_init(pos_m: np.ndarray, cfg: KalmanConfig) -> KalmanState:
    """Start a track at its first measured position [2] with unknown velocity."""
    cov = np.diag([cfg.meas_noise_m ** 2] * 2 + [cfg.init_vel_std_mps ** 2] * 2)
    return KalmanState(np.array([pos_m[0], pos_m[1], 0.0, 0.0]), cov, 1)


def kalman_step(state: KalmanState, pos_m: np.ndarray, cfg: KalmanConfig) -> KalmanState:
    """
    Predict one sample ahead, then update with the measured position [2] (global, metres).
    """
    F, Q, H, R = cv_matrices(cfg)
    mean, cov = F @ state.mean, F @ state.cov @ F.T + Q
    gain = cov @ H.T @ np.linalg.inv(H @ cov @ H.T + R)  # [4, 2]
    mean = mean + gain @ (pos_m - H @ mean)
    cov = (np.eye(4) - gain @ H) @ cov
    return KalmanState(mean, cov, state.n_obs + 1)


def kalman_predict(state: KalmanState, cfg: KalmanConfig) -> KalmanState:
    """Predict one sample ahead without a measurement (track missing in a frame)."""
    F, Q, _, _ = cv_matrices(cfg)
    return KalmanState(F @ state.mean, F @ state.cov @ F.T + Q, state.n_obs)


def to_global_xy(agents: FrameAgents) -> np.ndarray:
    """Agent positions [N, 2] in the global frame (level ego pose)."""
    pose = agents.pose_global_from_ego
    return agents.pos_m @ pose[:2, :2].T + pose[:2, 3]


def global_vel_to_ego(vel_global: np.ndarray, pose_global_from_ego: np.ndarray) -> np.ndarray:
    """Rotate global velocities [N, 2] into the ego frame of `pose_global_from_ego`."""
    return vel_global @ invert_pose(pose_global_from_ego)[:2, :2].T


def update_frame(agents: FrameAgents, states: dict[int, KalmanState], cfg: KalmanConfig) -> FrameAgents:
    """
    Advance every live track by one sample and write velocities of tracked agents.

    Args:
        agents: agents of the current sample (own ego frame).
        states: track id -> filter state, updated in place.
        cfg:    Kalman config.

    Returns:
        Copy of `agents` with vel_mps / has_history set for tracked, non-ego agents.
    """
    seen = {}
    pos_global = to_global_xy(agents)
    for row, track_id in enumerate(agents.track_id):
        if track_id < 0 or agents.is_ego[row]:
            continue
        prior = states.get(int(track_id))
        states[int(track_id)] = kalman_init(pos_global[row], cfg) if prior is None else kalman_step(prior, pos_global[row], cfg)
        seen[int(track_id)] = row
    for track_id in set(states) - set(seen):
        states[track_id] = kalman_predict(states[track_id], cfg)
    return write_track_velocities(agents, states, seen, cfg)


def write_track_velocities(agents: FrameAgents, states: dict[int, KalmanState], seen: dict[int, int],
                           cfg: KalmanConfig) -> FrameAgents:
    """Copy filtered velocities of tracks with enough observations into the agents' rows."""
    vel_mps, has_history = agents.vel_mps.copy(), agents.has_history.copy()
    for track_id, row in seen.items():
        if states[track_id].n_obs >= cfg.min_observations:
            vel_mps[row] = global_vel_to_ego(states[track_id].mean[None, 2:], agents.pose_global_from_ego)[0]
            has_history[row] = True
    return replace(agents, vel_mps=vel_mps, has_history=has_history)


def apply_track_velocities(frames: list[FrameAgents], cfg: KalmanConfig) -> list[FrameAgents]:
    """
    Run one Kalman filter per track through a scene (frames in time order, every sample).

    Args:
        frames: FrameAgents per sample, each in its own ego frame.
        cfg:    Kalman config.

    Returns:
        New list of FrameAgents with track velocities.
    """
    states: dict[int, KalmanState] = {}
    return [update_frame(agents, states, cfg) for agents in frames]
