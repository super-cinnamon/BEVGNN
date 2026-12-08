"""
scene_arrays.py

Rearranges the agent_state rows of ONE scene into dense time x instance arrays, so that
label computations are vectorised. Missing (instance not present at a tick) is NaN.

Inputs : agent_state rows of one scene (common.schemas.AGENT_STATE_COLUMNS, global frame)
Outputs: SceneArrays ([T, N] arrays, metres, m/s, radians, seconds)
Used by: labels/pair_future.py, labels/actions.py, labels/derive.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SceneArrays:
    """
    Dense per-scene arrays (T samples, N instances, global right-handed frame).

    Attributes:
        scene_token:   scene token.
        sample_tokens: [T] sample tokens, time-ordered.
        t_s:           [T] sample times, seconds.
        instances:     [N] instance tokens.
        category:      [N] fine class names.
        is_ego:        [N] bool.
        present:       [T, N] bool.
        xy_m:          [T, N, 2] positions (NaN when absent).
        yaw_rad:       [T, N] headings.
        vel_mps:       [T, N, 2] planar velocities.
        yaw_rate_rps:  [T, N].
        width_m:       [N] footprint width (median over the scene).
        length_m:      [N] footprint length (median over the scene).
    """

    scene_token: str
    sample_tokens: np.ndarray
    t_s: np.ndarray
    instances: np.ndarray
    category: np.ndarray
    is_ego: np.ndarray
    present: np.ndarray
    xy_m: np.ndarray
    yaw_rad: np.ndarray
    vel_mps: np.ndarray
    yaw_rate_rps: np.ndarray
    width_m: np.ndarray
    length_m: np.ndarray

    def speed_mps(self) -> np.ndarray:
        """[T, N] planar speed, m/s (NaN when absent)."""
        return np.linalg.norm(self.vel_mps, axis=-1)


def pivot_column(rows: pd.DataFrame, column: str, t_idx: np.ndarray, n_idx: np.ndarray,
                 shape: tuple[int, int]) -> np.ndarray:
    """Scatter one numeric column into a NaN-filled [T, N] array."""
    out = np.full(shape, np.nan)
    out[t_idx, n_idx] = rows[column].to_numpy(dtype=float)
    return out


def instance_attributes(rows: pd.DataFrame, instances: np.ndarray) -> pd.DataFrame:
    """Per-instance category, is_ego and median footprint size, indexed like `instances`."""
    grouped = rows.groupby("instance_token")
    attrs = grouped.agg(category=("category", "first"), is_ego=("is_ego", "first"),
                        w_m=("w_m", "median"), l_m=("l_m", "median"))
    return attrs.loc[instances]


def build_scene_arrays(rows: pd.DataFrame) -> SceneArrays:
    """
    Dense arrays of one scene.

    Args:
        rows: agent_state rows of a single scene.

    Returns:
        SceneArrays.
    """
    samples = rows[["t_us", "sample_token"]].drop_duplicates().sort_values("t_us")
    instances = np.sort(rows["instance_token"].unique())
    t_idx = pd.Index(samples["sample_token"]).get_indexer(rows["sample_token"])
    n_idx = pd.Index(instances).get_indexer(rows["instance_token"])
    shape = (len(samples), len(instances))
    attrs = instance_attributes(rows, instances)
    present = np.zeros(shape, dtype=bool)
    present[t_idx, n_idx] = True
    cols = {c: pivot_column(rows, c, t_idx, n_idx, shape) for c in ("x_m", "y_m", "vx_mps", "vy_mps")}
    return SceneArrays(
        scene_token=str(rows["scene_token"].iloc[0]),
        sample_tokens=samples["sample_token"].to_numpy(),
        t_s=samples["t_us"].to_numpy() / 1e6,
        instances=instances,
        category=attrs["category"].to_numpy(),
        is_ego=attrs["is_ego"].to_numpy(dtype=bool),
        present=present,
        xy_m=np.stack([cols["x_m"], cols["y_m"]], axis=-1),
        yaw_rad=pivot_column(rows, "yaw_rad", t_idx, n_idx, shape),
        vel_mps=np.stack([cols["vx_mps"], cols["vy_mps"]], axis=-1),
        yaw_rate_rps=pivot_column(rows, "yaw_rate_rps", t_idx, n_idx, shape),
        width_m=attrs["w_m"].to_numpy(dtype=float),
        length_m=attrs["l_m"].to_numpy(dtype=float),
    )
