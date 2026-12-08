"""
imu.py

Builds and writes the `imu` extension table (spec §6.3): accelerometer and gyroscope per
simulator tick (all ticks, not only samples), converted to the right-handed frame.

Inputs : all raw frames of a scene
Outputs: IMU_COLUMNS DataFrame; ext/imu/<scene>.parquet
Used by: export_scene.py; consumed by audit/lean.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.carla_frames import carla_angular_velocity_to_rh, carla_vector_to_rh
from ptw_risk.common.schemas import IMU_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "imu"
US_PER_S = 1e6


def imu_row(frame: dict[str, Any], scene_tok: str) -> dict:
    """
    One IMU row. The CARLA gyroscope reports rad/s; the mirror rule for axial vectors is
    the one of carla_angular_velocity_to_rh, which takes deg/s, hence the conversion.
    """
    imu = frame["ego"]["imu"]
    acc = carla_vector_to_rh(*imu["acc"])
    gyro = carla_angular_velocity_to_rh(*np.rad2deg(imu["gyro"]))
    return {"scene_token": scene_tok, "t_us": int(round(frame["t_s"] * US_PER_S)),
            "acc_x_mps2": acc[0], "acc_y_mps2": acc[1], "acc_z_mps2": acc[2],
            "gyro_x_rps": gyro[0], "gyro_y_rps": gyro[1], "gyro_z_rps": gyro[2]}


def build_imu(frames: list[dict[str, Any]], scene_tok: str) -> pd.DataFrame:
    """IMU table of one scene (every tick that carries IMU data)."""
    rows = [imu_row(f, scene_tok) for f in frames if f.get("ego", {}).get("imu")]
    return pd.DataFrame(rows, columns=IMU_COLUMNS)


def write_imu(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/imu/<scene>.parquet."""
    return write_ext_table(df, IMU_COLUMNS, data_root, TABLE, scene_name)
