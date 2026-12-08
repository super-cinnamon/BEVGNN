"""
table_io.py

Writes / reads one nuScenes-style JSON table, and the token helpers shared by the table
builders.

Inputs : list of row dicts, data root, version folder name
Outputs: <data_root>/<version_dir>/<table>.json
Used by: every builder in nuscenes_tables/, export_dataset.py, audit/
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.io.json_io import read_json, write_json
from ptw_risk.common.tokens import make_token

EMPTY_TOKEN = ""

TABLE_NAMES = ("log", "scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose",
               "category", "attribute", "instance", "sample_annotation")


def table_path(data_root: Path, version_dir: str, table: str) -> Path:
    """Path of one JSON table."""
    return Path(data_root) / version_dir / f"{table}.json"


def write_nuscenes_table(rows: list[dict], data_root: Path, version_dir: str, table: str) -> Path:
    """Write a JSON table (list of rows)."""
    path = table_path(data_root, version_dir, table)
    write_json(rows, path, indent=0)
    return path


def read_nuscenes_table(data_root: Path, version_dir: str, table: str) -> list[dict] | None:
    """Read a JSON table; None if absent."""
    path = table_path(data_root, version_dir, table)
    return read_json(path) if path.exists() else None


def link_prev_next(rows: list[dict]) -> None:
    """Fill `prev` / `next` tokens of time-ordered rows in place (nuScenes linked lists)."""
    for i, row in enumerate(rows):
        row["prev"] = rows[i - 1]["token"] if i > 0 else EMPTY_TOKEN
        row["next"] = rows[i + 1]["token"] if i + 1 < len(rows) else EMPTY_TOKEN


def log_token(scene_name: str) -> str:
    """Token of the log row of a scene (one log per scene)."""
    return make_token("log", scene_name)


def ego_pose_token(scene_name: str, frame: int) -> str:
    """Token of the ego pose of a sample."""
    return make_token("ego_pose", scene_name, frame)


def calibrated_sensor_token(scene_name: str, channel: str) -> str:
    """Token of a per-scene channel calibration (mounts differ per scene)."""
    return make_token("calibrated_sensor", scene_name, channel)


def sensor_token(channel: str) -> str:
    """Token of a sensor channel (dataset-wide)."""
    return make_token("sensor", channel)


def category_token(name: str) -> str:
    """Token of a category."""
    return make_token("category", name)


def attribute_token(name: str) -> str:
    """Token of an attribute."""
    return make_token("attribute", name)


def annotation_token(scene_name: str, frame: int, actor_id: int) -> str:
    """Token of one sample annotation."""
    return make_token("sample_annotation", scene_name, frame, actor_id)


def ego_rider_instance_token(scene_name: str, ego_actor_id: int) -> str:
    """Token of the ego rider instance (the rider is not a separate CARLA actor)."""
    return make_token("instance", scene_name, ego_actor_id, "rider")
