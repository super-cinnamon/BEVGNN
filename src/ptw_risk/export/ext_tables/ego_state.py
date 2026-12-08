"""
ego_state.py

Builds and writes the `ego_state` extension table (spec §6.3): per sample, ego pose
(ground point below the rig), speed, longitudinal acceleration, yaw rate, kinematic lean
θ = atan(v · yaw_rate / g) (spec §5.2), lean estimated from the IMU, and controls.

Inputs : selected raw frames, ego poses, ego rows of agent_state, export config
Outputs: EGO_STATE_COLUMNS DataFrame; ext/ego_state/<scene>.parquet
Used by: export_scene.py; consumed by graphs/ego_node.py, audit/lean.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.carla_frames import carla_vector_to_rh
from ptw_risk.common.geometry.rotations import matrix_to_ypr
from ptw_risk.common.schemas import EGO_STATE_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "ego_state"


def kinematic_lean_rad(speed_mps: np.ndarray, yaw_rate_rps: np.ndarray, gravity_mps2: float) -> np.ndarray:
    """
    Steady-turn lean angle θ = atan(v · ω / g) (spec §5.2), positive when turning left.

    Args:
        speed_mps:    [N] ego speed.
        yaw_rate_rps: [N] ego yaw rate (right-handed, positive left).
        gravity_mps2: g.
    """
    return np.arctan(speed_mps * yaw_rate_rps / gravity_mps2)


def imu_lean_rad(frame: dict[str, Any], gravity_mps2: float) -> float:
    """
    Lean estimated from the IMU lateral acceleration, atan(a_y / g).

    VERIFY (spec §22): with the upright ego of lean option B the CARLA IMU lateral
    acceleration equals the centripetal acceleration; noise is the IMU's own.
    """
    acc_rh = carla_vector_to_rh(*frame["ego"]["imu"]["acc"])
    return float(np.arctan(acc_rh[1] / gravity_mps2))


def ego_row(frame: dict[str, Any], pose: np.ndarray, ego: pd.Series, gravity_mps2: float) -> dict:
    """One EGO_STATE_COLUMNS row (lean_true filled in later, vectorised)."""
    control = frame["ego"]["control"]
    yaw = np.array([np.cos(ego["yaw_rad"]), np.sin(ego["yaw_rad"])])
    return {
        "sample_token": ego["sample_token"], "t_us": int(ego["t_us"]),
        "x_m": pose[0, 3], "y_m": pose[1, 3], "z_m": pose[2, 3], "yaw_rad": matrix_to_ypr(pose[:3, :3])[0],
        "speed_mps": float(np.hypot(ego["vx_mps"], ego["vy_mps"])),
        "accel_mps2": float(np.array([ego["ax_mps2"], ego["ay_mps2"]]) @ yaw),
        "yaw_rate_rps": float(ego["yaw_rate_rps"]), "lean_imu_rad": imu_lean_rad(frame, gravity_mps2),
        "throttle": control["throttle"], "steer": control["steer"], "brake": control["brake"],
    }


def build_ego_state(frames: list[dict[str, Any]], poses: list[np.ndarray], agent_state: pd.DataFrame,
                    gravity_mps2: float, scene_tok: str) -> pd.DataFrame:
    """
    The ego_state table of one scene.

    Args:
        frames:       selected raw frames.
        poses:        [4, 4] global-from-ego pose per frame (same order).
        agent_state:  agent_state table of the scene (ego rows used).
        gravity_mps2: g (config: export.gravity_mps2).
        scene_tok:    scene token.

    Returns:
        EGO_STATE_COLUMNS DataFrame, one row per sample.
    """
    ego_rows = agent_state[agent_state["is_ego"]].set_index("frame")
    rows = [ego_row(f, p, ego_rows.loc[f["frame"]], gravity_mps2) for f, p in zip(frames, poses)]
    df = pd.DataFrame(rows)
    df["scene_token"] = scene_tok
    df["lean_true_rad"] = kinematic_lean_rad(df["speed_mps"].to_numpy(), df["yaw_rate_rps"].to_numpy(), gravity_mps2)
    return df[EGO_STATE_COLUMNS]


def write_ego_state(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/ego_state/<scene>.parquet."""
    return write_ext_table(df, EGO_STATE_COLUMNS, data_root, TABLE, scene_name)
