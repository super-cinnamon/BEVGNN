"""
write_tables.py

Writes the dataset tables of one real recording (spec §18), same schema as the synthetic
dataset but without ground-truth tables:

    <real_root>/v2.0/{log,scene,sample,sensor,calibrated_sensor,ego_pose,sample_data}.json
    <real_root>/ext/imu/<scene_name>.parquet        (common.schemas.IMU_COLUMNS)
    <real_root>/ext/ego_state/<scene_name>.parquet  (subset of EGO_STATE_COLUMNS)

JSON tables are upserted by token so several recordings share one folder. Timestamps are
microseconds since the start of the recording. The single camera is `CAM_360`, camera
model "spherical" (equirect, spec §4 conventions), mounted `camera_height_m` above the
ego origin.

Inputs : scene name, frame paths, ego pose table, IMU table, RealDataConfig, real_root
Outputs: JSON / Parquet files
Used by: real_data/ingest.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.rotations import yaw_to_quaternion
from ptw_risk.common.io.json_io import read_json, write_json
from ptw_risk.common.io.parquet_io import write_table
from ptw_risk.common.schemas import EGO_STATE_COLUMNS, IMU_COLUMNS
from ptw_risk.common.tokens import make_token, sample_data_token, sample_token, scene_token
from ptw_risk.real_data.config_schema import RealDataConfig

CHANNEL = "CAM_360"
CAMERA_MODEL = "spherical"
US_PER_S = 1_000_000


def t_us(t_s: np.ndarray | float) -> np.ndarray:
    """Seconds -> int64 microseconds."""
    return np.round(np.asarray(t_s) * US_PER_S).astype(np.int64)


def linked(tokens: list[str], index: int) -> tuple[str, str]:
    """(prev, next) tokens of item `index` of an ordered list ('' at the ends, nuScenes style)."""
    prev_token = tokens[index - 1] if index > 0 else ""
    next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
    return prev_token, next_token


def sensor_records(scene_name: str, cfg: RealDataConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """`sensor` and `calibrated_sensor` rows of the 360 camera (one calibration per scene)."""
    sensor_tok = make_token("sensor", CHANNEL)
    sensor = {"token": sensor_tok, "channel": CHANNEL, "modality": "camera", "camera_model": CAMERA_MODEL}
    calibrated = {"token": make_token("calibrated_sensor", scene_name, CHANNEL), "sensor_token": sensor_tok,
                  "translation": [0.0, 0.0, cfg.camera_height_m], "rotation": [1.0, 0.0, 0.0, 0.0],
                  "camera_intrinsic": [], "camera_model": CAMERA_MODEL,
                  "width": cfg.equirect_width_px, "height": cfg.equirect_height_px}
    return sensor, calibrated


def sample_records(scene_name: str, times_us: np.ndarray, cfg: RealDataConfig) -> list[dict[str, Any]]:
    """`sample` rows, one per frame; every `keyframe_every`-th sample is a keyframe."""
    tokens = [sample_token(scene_name, k) for k in range(len(times_us))]
    return [{"token": tok, "timestamp": int(times_us[k]), "scene_token": scene_token(scene_name),
             "prev": linked(tokens, k)[0], "next": linked(tokens, k)[1], "is_keyframe": k % cfg.keyframe_every == 0}
            for k, tok in enumerate(tokens)]


def ego_pose_records(scene_name: str, poses: pd.DataFrame) -> list[dict[str, Any]]:
    """`ego_pose` rows: translation (x, y, z) and yaw quaternion (w, x, y, z)."""
    return [{"token": make_token("ego_pose", scene_name, k), "timestamp": int(t_us(row.t_s)),
             "translation": [float(row.x_m), float(row.y_m), float(row.z_m)],
             "rotation": yaw_to_quaternion(float(row.yaw_rad)).tolist()}
            for k, row in enumerate(poses.itertuples())]


def sample_data_records(scene_name: str, frame_paths: list[str], times_us: np.ndarray,
                        cfg: RealDataConfig) -> list[dict[str, Any]]:
    """`sample_data` rows linking each frame image to its sample, ego pose and calibration."""
    tokens = [sample_data_token(scene_name, k, CHANNEL) for k in range(len(frame_paths))]
    calibrated_token = make_token("calibrated_sensor", scene_name, CHANNEL)
    return [{"token": tok, "sample_token": sample_token(scene_name, k),
             "ego_pose_token": make_token("ego_pose", scene_name, k), "calibrated_sensor_token": calibrated_token,
             "timestamp": int(times_us[k]), "fileformat": "jpg", "is_key_frame": k % cfg.keyframe_every == 0,
             "height": cfg.equirect_height_px, "width": cfg.equirect_width_px, "filename": frame_paths[k],
             "prev": linked(tokens, k)[0], "next": linked(tokens, k)[1]}
            for k, tok in enumerate(tokens)]


def scene_and_log_records(scene_name: str, samples: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """`scene` and `log` rows of a real recording."""
    log_token = make_token("log", scene_name)
    log_row = {"token": log_token, "logfile": scene_name, "vehicle": "2RLS", "date_captured": "", "location": "real"}
    scene = {"token": scene_token(scene_name), "log_token": log_token, "nbr_samples": len(samples),
             "first_sample_token": samples[0]["token"], "last_sample_token": samples[-1]["token"],
             "name": scene_name, "description": "2RLS GoPro recording", "town": "real", "weather": "unknown",
             "time_of_day": "unknown", "scenario_type": "real", "split": "real"}
    return scene, log_row


def upsert_json_table(path: Path, records: list[dict[str, Any]]) -> None:
    """Insert or replace rows by token in a JSON table file (list of dicts)."""
    existing = read_json(path) if path.exists() else []
    by_token = {row["token"]: row for row in existing}
    by_token.update({row["token"]: row for row in records})
    write_json(list(by_token.values()), path)


def imu_frame(scene_name: str, imu: pd.DataFrame) -> pd.DataFrame:
    """IMU telemetry in common.schemas.IMU_COLUMNS order."""
    out = imu.drop(columns=["t_s"]).copy()
    out.insert(0, "t_us", t_us(imu["t_s"].to_numpy()))
    out.insert(0, "scene_token", scene_token(scene_name))
    return out[IMU_COLUMNS]


def ego_state_frame(scene_name: str, poses: pd.DataFrame) -> pd.DataFrame:
    """ego_state rows available from GPS (no controls or lean for real data: NaN)."""
    out = pd.DataFrame({"scene_token": scene_token(scene_name),
                        "sample_token": [sample_token(scene_name, k) for k in range(len(poses))],
                        "t_us": t_us(poses["t_s"].to_numpy())})
    for column in ("x_m", "y_m", "z_m", "yaw_rad", "speed_mps", "accel_mps2", "yaw_rate_rps"):
        out[column] = poses[column].to_numpy()
    for column in ("lean_true_rad", "lean_imu_rad", "throttle", "steer", "brake"):
        out[column] = np.nan
    return out[EGO_STATE_COLUMNS]


def write_real_tables(scene_name: str, frame_paths: list[str], poses: pd.DataFrame, imu: pd.DataFrame,
                      cfg: RealDataConfig, real_root: Path) -> None:
    """
    Write every table of one recording.

    Args:
        scene_name:  recording name.
        frame_paths: frame file names relative to real_root, in frame order.
        poses:       ego_pose_table output (one row per frame).
        imu:         telemetry IMU table.
        cfg:         real-data config.
        real_root:   paths.real_root.
    """
    times_us = t_us(poses["t_s"].to_numpy())
    samples = sample_records(scene_name, times_us, cfg)
    scene, log_row = scene_and_log_records(scene_name, samples)
    sensor, calibrated = sensor_records(scene_name, cfg)
    tables = {"log": [log_row], "scene": [scene], "sample": samples, "sensor": [sensor],
              "calibrated_sensor": [calibrated], "ego_pose": ego_pose_records(scene_name, poses),
              "sample_data": sample_data_records(scene_name, frame_paths, times_us, cfg)}
    for name, records in tables.items():
        upsert_json_table(real_root / "v2.0" / f"{name}.json", records)
    write_table(imu_frame(scene_name, imu), real_root / "ext" / "imu" / f"{scene_name}.parquet")
    write_table(ego_state_frame(scene_name, poses), real_root / "ext" / "ego_state" / f"{scene_name}.parquet")
