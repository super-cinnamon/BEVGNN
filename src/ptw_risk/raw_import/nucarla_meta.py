"""
nucarla_meta.py

Builds scene_meta.json (common/raw_format.py RAW_SCENE_META_KEYS) from a nucarla meta.json.

nucarla stores each cube camera's absolute rotation in the ego actor frame
(`rigs.<rig>.<CAM>.carla_rotation_pyr` = rig mount composed with the face rotation);
the raw layout wants the mount (`ego.mount`) and each face relative to it (`rig.faces`),
so each face rotation is recovered as R_mount^T R_camera.

Inputs : nucarla meta.json dict, crash frame, RawImportConfig
Outputs: scene_meta dict
Used by: run.py
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ptw_risk.raw_import.carla_rotation import carla_rotation_matrix_rh, rh_matrix_to_carla_rotation
from ptw_risk.raw_import.config_schema import RawImportConfig

OPT_SUFFIX = "_Opt"   # CARLA "layered" map names (Town01_Opt) share the OpenDRIVE of Town01


def town_name(map_name: str) -> str:
    """OpenDRIVE town name of a CARLA map name, e.g. 'Town01_Opt' -> 'Town01'."""
    return map_name[: -len(OPT_SUFFIX)] if map_name.endswith(OPT_SUFFIX) else map_name


def rig_mount(meta: dict[str, Any], rig: str) -> dict[str, float]:
    """Rig mount {x, y, z, pitch, yaw, roll} relative to the ego actor (CARLA, m, deg)."""
    mount = meta["rig_mounts"][rig]
    return {key: float(mount.get(key) or 0.0) for key in ("x", "y", "z", "pitch", "yaw", "roll")}


def relative_face_rotation(mount: dict[str, float], camera_pyr_deg: list[float]) -> dict[str, float]:
    """
    Rotation of one camera relative to the rig mount, CARLA convention.

    Args:
        mount:          rig mount (pitch, yaw, roll degrees used).
        camera_pyr_deg: [3] camera rotation in the ego actor frame (pitch, yaw, roll), degrees.

    Returns:
        {"pitch", "yaw", "roll"} degrees, such that mount @ face = camera.
    """
    rot_mount = carla_rotation_matrix_rh(mount["pitch"], mount["yaw"], mount["roll"])
    rot_camera = carla_rotation_matrix_rh(*camera_pyr_deg)
    return rh_matrix_to_carla_rotation(rot_mount.T @ rot_camera)


def rig_block(meta: dict[str, Any], mount: dict[str, float], cfg: RawImportConfig) -> dict[str, Any]:
    """The raw `rig` block: name, face size and every face rotation relative to the mount."""
    cameras = meta["rigs"][cfg.source_rig]
    faces = {face: relative_face_rotation(mount, cameras[folder]["carla_rotation_pyr"])
             for face, folder in cfg.face_folders.items()}
    sizes = {int(cameras[folder]["width"]) for folder in cfg.face_folders.values()}
    if len(sizes) != 1:
        raise ValueError(f"cube faces of {meta['scene']} have different sizes: {sorted(sizes)}")
    return {"name": cfg.source_rig, "face_size_px": sizes.pop(), "faces": faces}


def time_of_day(meta: dict[str, Any], cfg: RawImportConfig) -> str:
    """'day' or 'night' from the sun altitude of the weather preset."""
    altitude_deg = float(meta["weather_params"]["sun_altitude_angle"])
    return "night" if altitude_deg < cfg.night_sun_altitude_deg else "day"


def build_scene_meta(meta: dict[str, Any], crash_frame: int | None, cfg: RawImportConfig) -> dict[str, Any]:
    """
    scene_meta.json content of one nucarla scene.

    Args:
        meta:        nucarla meta.json.
        crash_frame: first collision frame (0-based frame index) or None.
        cfg:         import config.

    Returns:
        dict with the RAW_SCENE_META_KEYS.
    """
    mount = rig_mount(meta, cfg.source_rig)
    return {
        "scene_name": meta["scene"], "town": town_name(meta["map"]), "weather": meta["weather"],
        "time_of_day": time_of_day(meta, cfg), "traffic_density": meta["city"], "seed": int(meta["seed"]),
        "scenario_type": meta["scenario"], "carla_version": meta["carla_version"],
        "generator_commit": meta["generator_commit"], "fixed_delta_seconds": float(np.round(1.0 / meta["fps"], 6)),
        "two_pass": True,
        "ego": {"actor_id": int(meta["ego_id"]), "blueprint": meta["ego_type"], "mount": mount},
        "rig": rig_block(meta, mount, cfg), "crash_frame": crash_frame,
    }
