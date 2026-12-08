"""Tests for write_tables.py and hand_labels.py."""
import numpy as np
import pandas as pd
import pytest

from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.io.mask_io import write_mask
from ptw_risk.common.io.parquet_io import read_table
from ptw_risk.common.schemas import EVENT_COLUMNS, IMU_COLUMNS
from ptw_risk.common.tokens import sample_token, scene_token
from ptw_risk.real_data.config_schema import load_real_data_config
from ptw_risk.real_data.hand_labels import events_from_labels, import_ego_masks
from ptw_risk.real_data.write_tables import write_real_tables


def make_inputs(n):
    poses = pd.DataFrame({"t_s": np.arange(n) / 10.0, "x_m": np.arange(n, dtype=float), "y_m": 0.0, "z_m": 0.0,
                          "yaw_rad": 0.0, "speed_mps": 10.0, "accel_mps2": 0.0, "yaw_rate_rps": 0.0})
    imu = pd.DataFrame({"t_s": [0.0, 0.005], "acc_x_mps2": [0.0, 0.1], "acc_y_mps2": 0.0, "acc_z_mps2": 9.81,
                        "gyro_x_rps": 0.0, "gyro_y_rps": 0.0, "gyro_z_rps": 0.0})
    return poses, imu


def test_tables(tmp_path):
    cfg = load_real_data_config()
    poses, imu = make_inputs(7)
    frames = [f"samples/CAM_360/rec/{k:06d}.jpg" for k in range(7)]
    write_real_tables("rec", frames, poses, imu, cfg, tmp_path)
    write_real_tables("rec", frames, poses, imu, cfg, tmp_path)  # upsert: no duplicates
    samples = read_json(tmp_path / "v2.0" / "sample.json")
    assert len(samples) == 7 and samples[1]["timestamp"] == 100_000
    assert [s["is_keyframe"] for s in samples] == [True, False, False, False, False, True, False]
    assert samples[0]["prev"] == "" and samples[0]["next"] == samples[1]["token"]
    sensor = read_json(tmp_path / "v2.0" / "sensor.json")[0]
    assert sensor["channel"] == "CAM_360" and sensor["camera_model"] == "spherical"
    data = read_json(tmp_path / "v2.0" / "sample_data.json")
    assert data[3]["filename"] == frames[3] and data[3]["sample_token"] == sample_token("rec", 3)
    assert read_json(tmp_path / "v2.0" / "scene.json")[0]["nbr_samples"] == 7
    assert list(read_table(tmp_path / "ext" / "imu" / "rec.parquet").columns) == IMU_COLUMNS


def test_events_from_labels():
    labels = pd.DataFrame({"scene_name": ["rec"], "t_start_s": [1.26], "t_end_s": [3.0], "event_type": ["near_miss"]})
    events = events_from_labels(labels, load_real_data_config())
    row = events.iloc[0]
    assert list(events.columns[: len(EVENT_COLUMNS)]) == EVENT_COLUMNS
    assert row.t_us == 1_260_000 and row.t_end_us == 3_000_000 and row.source == "human"
    assert row.sample_token == sample_token("rec", 13) and row.scene_token == scene_token("rec")
    with pytest.raises(ValueError):
        events_from_labels(pd.DataFrame({"scene_name": ["x"]}), load_real_data_config())


def test_ego_masks(tmp_path):
    mask = np.zeros((4, 4), np.uint8)
    mask[3, :] = 1
    mask[2, 1] = 2
    write_mask(mask, tmp_path / "in" / "000012.png")
    index = import_ego_masks(tmp_path / "in", "rec", load_real_data_config(), tmp_path / "root")
    assert index.iloc[0].ego_vehicle_px == 4 and index.iloc[0].ego_rider_px == 1 and index.iloc[0].frame == 12
    assert (tmp_path / "root" / index.iloc[0].filename).exists()
    write_mask(np.full((2, 2), 7, np.uint8), tmp_path / "bad" / "000001.png")
    with pytest.raises(ValueError):
        import_ego_masks(tmp_path / "bad", "rec", load_real_data_config(), tmp_path / "root")
