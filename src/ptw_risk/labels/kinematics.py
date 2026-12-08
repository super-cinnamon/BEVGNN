"""
kinematics.py

Velocities and accelerations from positions by central differences (spec §6.2, §7).
CARLA reports zero velocity for AI walkers, so pedestrian kinematics always come from
positions.

Inputs : positions [T, ...] (metres) and times [T] (seconds); agent_state tables
Outputs: derivatives [T, ...]; agent_state with recomputed velocity / acceleration
Used by: export/ (agent_state, sample_annotation), labels/scene_arrays.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def central_difference(values: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """
    Time derivative by central differences, one-sided at both ends.

    Handles non-uniform time steps (second-order accurate inside, first-order at ends).

    Args:
        values: [T, ...] samples (any unit X).
        t_s:    [T] strictly increasing times, seconds.

    Returns:
        [T, ...] derivative, unit X / s. Zeros when T < 2.

    Example:
        >>> central_difference(np.array([0.0, 1.0, 4.0]), np.array([0.0, 1.0, 2.0]))
        array([1., 2., 3.])
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.zeros_like(values)
    return np.gradient(values, np.asarray(t_s, dtype=float), axis=0, edge_order=1)


def unwrap_yaw_rate(yaw_rad: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """
    Yaw rate [T] (rad/s) from headings [T] (rad), unwrapping the +-pi jump first.
    """
    return central_difference(np.unwrap(np.asarray(yaw_rad, dtype=float)), t_s)


def recompute_instance_kinematics(track: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute velocity, acceleration and yaw rate of ONE instance from its positions.

    Args:
        track: agent_state rows of one instance (any order), global frame.

    Returns:
        Copy sorted by t_us with vx/vy/vz, ax/ay/az and yaw_rate_rps replaced.
    """
    track = track.sort_values("t_us").copy()
    t_s = track["t_us"].to_numpy() / 1e6
    vel = central_difference(track[["x_m", "y_m", "z_m"]].to_numpy(), t_s)  # [T, 3]
    acc = central_difference(vel, t_s)  # [T, 3]
    track[["vx_mps", "vy_mps", "vz_mps"]] = vel
    track[["ax_mps2", "ay_mps2", "az_mps2"]] = acc
    track["yaw_rate_rps"] = unwrap_yaw_rate(track["yaw_rad"].to_numpy(), t_s)
    return track


def fill_kinematics_from_positions(agent_state: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """
    Replace simulator kinematics by position differences for the given categories.

    Args:
        agent_state: table with common.schemas.AGENT_STATE_COLUMNS.
        categories:  fine classes to recompute (e.g. ["pedestrian"]).

    Returns:
        New table, same columns; rows of other categories unchanged.
    """
    selected = agent_state["category"].isin(categories)
    if not selected.any():
        return agent_state.copy()
    keys = ["scene_token", "instance_token"]
    recomputed = [recompute_instance_kinematics(g) for _, g in agent_state[selected].groupby(keys)]
    out = pd.concat([agent_state[~selected]] + recomputed)
    return out.sort_values(["scene_token", "t_us", "instance_token"]).reset_index(drop=True)
