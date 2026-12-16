"""
nucarla_actors.py

Converts one nucarla frames.jsonl record into a raw frame object of common/raw_format.py
(CARLA convention is kept: nucarla already stores CARLA world coordinates).

nucarla gives each non-ego actor only its box centre, so `loc` is set to the centre and
`bbox_loc` to zero; for the ego, `loc` is the actor location and `bbox_loc` the centre
offset in the actor frame (export/ego_frame.py places the ego frame from `loc`).
nucarla lists the actors within 80 m of the ego, not all actors.

Inputs : nucarla frame dict (keys idx, t, ego, imu, actors), RawImportConfig
Outputs: raw frame dict (keys frame, t_s, actors, ego)
Used by: run.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.raw_import.carla_rotation import world_offset_to_actor_frame
from ptw_risk.raw_import.config_schema import RawImportConfig

EGO_ROLE = "ego"


def convert_other_actor(actor: dict[str, Any], cfg: RawImportConfig) -> dict[str, Any]:
    """Raw actor record of a non-ego nucarla actor (box centre used as the location)."""
    role = actor.get("role")
    if role not in cfg.role_map:
        raise ValueError(f"nucarla actor {actor.get('id')} ({actor.get('type_id')}) has role {role!r}, "
                         f"not in configs/raw_import.yaml role_map {sorted(cfg.role_map)}: add it there")
    return {
        "id": int(actor["id"]), "type_id": actor["type_id"], "role": cfg.role_map[role],
        "loc": actor["center"], "rot": actor["rotation"], "vel": actor["velocity"],
        "acc": actor["acceleration"], "ang_vel": actor["angular_velocity"],
        "extent": actor["extent"], "bbox_loc": [0.0, 0.0, 0.0],
    }


def convert_ego_actor(ego: dict[str, Any]) -> dict[str, Any]:
    """Raw actor record of the nucarla ego (location plus box-centre offset in its frame)."""
    offset_world = [c - l for c, l in zip(ego["bbox_center"], ego["location"])]
    return {
        "id": int(ego["id"]), "type_id": ego["type_id"], "role": EGO_ROLE,
        "loc": ego["location"], "rot": ego["rotation"], "vel": ego["velocity"],
        "acc": ego["acceleration"], "ang_vel": ego["angular_velocity"], "extent": ego["extent"],
        "bbox_loc": world_offset_to_actor_frame(offset_world, ego["rotation"]),
    }


def convert_imu(imu: dict[str, Any] | None) -> dict[str, list[float]] | None:
    """Raw IMU {acc, gyro}; nucarla's `accel` (m/s^2) and `gyro` (rad/s) are CARLA sensor axes."""
    if imu is None:
        return None
    return {"acc": imu["accel"], "gyro": imu["gyro"]}


def convert_frame(frame: dict[str, Any], cfg: RawImportConfig) -> dict[str, Any]:
    """
    Raw frame object of one nucarla frame. `frame` is nucarla's 0-based `idx` (the image
    file number), not the simulator frame.

    Args:
        frame: one parsed line of nucarla frames.jsonl.
        cfg:   import config.

    Returns:
        dict with keys frame, t_s, actors (ego first), ego.
    """
    ego = frame["ego"]
    actors = [convert_ego_actor(ego)] + [convert_other_actor(a, cfg) for a in frame["actors"]]
    ego_block = {"actor_id": int(ego["id"]), "control": ego["control"]}
    imu = convert_imu(frame.get("imu"))
    if imu is not None:
        ego_block["imu"] = imu
    return {"frame": int(frame["idx"]), "t_s": float(frame["t"]), "actors": actors, "ego": ego_block}
