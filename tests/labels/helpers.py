"""Builders of small hand-made agent_state tables for label tests."""
import numpy as np
import pandas as pd

from ptw_risk.common.schemas import AGENT_STATE_COLUMNS
from ptw_risk.labels.config_schema import load_labels_config


def agent_rows(instance: str, category: str, t_s: np.ndarray, xy: np.ndarray, vxy: np.ndarray,
               yaw: float = 0.0, size_wl=(2.0, 4.0), is_ego=False, scene="s0") -> pd.DataFrame:
    """Rows of one agent; xy [T, 2], vxy [T, 2], constant yaw and size."""
    n = len(t_s)
    row = {c: np.zeros(n) for c in AGENT_STATE_COLUMNS}
    row.update(scene_token=scene, sample_token=[f"{scene}_{i}" for i in range(n)], frame=np.arange(n),
               t_us=(t_s * 1e6).round().astype(np.int64), instance_token=instance, actor_id=hash(instance) % 1000,
               category=category, is_ego=is_ego, x_m=xy[:, 0], y_m=xy[:, 1], yaw_rad=yaw,
               vx_mps=vxy[:, 0], vy_mps=vxy[:, 1], w_m=size_wl[0], l_m=size_wl[1], h_m=1.5)
    return pd.DataFrame(row)[AGENT_STATE_COLUMNS]


def straight(t_s, start, vel):
    """Constant-velocity positions [T, 2] and velocities [T, 2]."""
    start, vel = np.asarray(start, float), np.asarray(vel, float)
    return start + t_s[:, None] * vel, np.tile(vel, (len(t_s), 1))


def cfg():
    return load_labels_config()
