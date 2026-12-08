"""
pass2_render.py

Pass 2 of generation (spec §5.1): replays the pass-1 CARLA recorder log in the same town
and weather, matches replayed actors to their pass-1 ids, poses the ego / cameras
(option B: cameras attached to the upright ego; option A': ego posed with the lean,
level cameras at the leaned mount) and renders every camera of the enabled rigs.

Also writes replay_frames.jsonl.gz and replay_meta.json for generation/replay_check.py.

Inputs : raw scene folder from pass 1, ScenePlan, GenerationConfig
Outputs: images/<CHANNEL>/*.jpg, inst/<CHANNEL>/*.png (ids = pass-1 ids), replay files
Used by: generation/generate_scene.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ptw_risk.common import raw_format as rf
from ptw_risk.common.io.json_io import iter_jsonl, write_json, write_jsonl
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.camera_output import carla_image_to_bgra, write_camera_frame
from ptw_risk.generation.config_schema import GenerationConfig
from ptw_risk.generation.ego_spawner import EgoMount
from ptw_risk.generation.lean_pose import lean_to_carla_roll_deg, level_camera_location_carla
from ptw_risk.generation.recorder import vec3
from ptw_risk.generation.replay_check import REPLAY_FRAMES_FILE, REPLAY_META_FILE, match_replay_ids
from ptw_risk.generation.rig_builder import CameraSpec, all_camera_specs, spawn_cameras
from ptw_risk.generation.scene_plan import ScenePlan
from ptw_risk.generation.sensors import SensorBuffer, attach_collision_sensor, listen_cameras
from ptw_risk.generation.traffic_spawner import destroy_actors
from ptw_risk.generation.world_setup import restore_settings, setup_world

log = get_logger(__name__)


@dataclass
class ReplayState:
    """Mutable state of the replay loop."""

    id_map: dict[int, int] = field(default_factory=dict)
    replay_frames: list[dict[str, Any]] = field(default_factory=list)
    crash_frame: Optional[int] = None


def mount_rh(mount: EgoMount) -> np.ndarray:
    """dash360 mount (CARLA axes, relative to the ego) in right-handed ego axes [3]."""
    return np.array([mount.x_m, -mount.y_m, mount.z_m])


def replay_actor_records(world: Any) -> list[dict[str, Any]]:
    """{id, type_id, loc} of every replayed vehicle and walker (replay ids)."""
    actors = list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.*"))
    return [{"id": a.id, "type_id": a.type_id, "loc": vec3(a.get_location()), "actor": a} for a in actors]


def replay_frame_record(frame: int, records: list[dict[str, Any]], id_map: dict[int, int]) -> dict[str, Any]:
    """Replay positions of one frame, in pass-1 ids (unmatched actors are skipped)."""
    actors = [{"id": id_map[r["id"]], "loc": r["loc"]} for r in records if r["id"] in id_map]
    return {"frame": frame, "actors": actors}


def start_replay(client: Any, scene_dir: Path, cfg: GenerationConfig) -> None:
    """Replay the whole recorder log from t = 0, keeping the hero (ego) actor."""
    client.set_replayer_time_factor(cfg.world.replay_time_factor)
    client.set_replayer_ignore_hero(False)
    # VERIFY (spec §22): replay start alignment with pass-1 tick 0; replay_check measures it.
    client.replay_file(str((scene_dir / rf.RECORDER_FILE).resolve()), 0.0, 0.0, 0, False)


def find_ego(records: list[dict[str, Any]], id_map: dict[int, int], ego_id: int) -> Any:
    """The replayed ego actor (the one mapped to the pass-1 ego id)."""
    for record in records:
        if id_map.get(record["id"]) == ego_id:
            return record["actor"]
    raise RuntimeError("replayed ego not found: actor id matching failed")


def pose_level_rig(ego: Any, cameras: dict[tuple[str, str], Any], specs: list[CameraSpec],
                   mount: EgoMount, lean_rad: float) -> None:
    """
    Option A': lean the ego, place free cameras level at the leaned mount position.

    VERIFY (spec §22): the replayer may overwrite the ego transform; check one frame.
    """
    import carla

    transform = ego.get_transform()
    ego_loc = np.array(vec3(transform.location))
    location = level_camera_location_carla(ego_loc, transform.rotation.yaw, mount_rh(mount), lean_rad)
    transform.rotation.roll = lean_to_carla_roll_deg(lean_rad)
    ego.set_transform(transform)
    for spec in specs:
        rotation = carla.Rotation(pitch=spec.rotation_deg[0], yaw=transform.rotation.yaw + spec.rotation_deg[1],
                                  roll=spec.rotation_deg[2])
        cameras[(spec.channel, spec.sensor_type)].set_transform(carla.Transform(carla.Location(*location), rotation))


def write_tick_images(scene_dir: Path, frame: int, world_frame: int, queues: dict, state: ReplayState,
                      jpeg_quality: int) -> None:
    """Write every camera image of one tick, remapping instance ids to pass-1 ids."""
    for (channel, sensor_type), frame_queue in queues.items():
        bgra = carla_image_to_bgra(frame_queue.wait_for(world_frame))
        write_camera_frame(scene_dir, channel, sensor_type, frame, bgra, state.id_map, jpeg_quality)


def load_recorded_frames(scene_dir: Path) -> list[dict[str, Any]]:
    """Pass-1 frames (actors, ego lean) in tick order."""
    return list(iter_jsonl(scene_dir / rf.FRAMES_FILE))


def render_frames(ctx: dict[str, Any], frames: list[dict[str, Any]], state: ReplayState) -> None:
    """
    Tick through the replay and render each recorded frame.

    `ctx` holds world, ego, cameras, queues, specs, buffer, cfg, scene_dir, mount.
    """
    cfg: GenerationConfig = ctx["cfg"]
    for raw in frames:
        if cfg.world.lean_mode == "A_prime":
            pose_level_rig(ctx["ego"], ctx["cameras"], ctx["specs"], ctx["mount"], raw["ego"].get("lean_rad", 0.0))
        world_frame = ctx["world"].tick()
        write_tick_images(ctx["scene_dir"], raw["frame"], world_frame, ctx["queues"], state,
                          cfg.rigs.image_jpeg_quality)
        state.replay_frames.append(replay_frame_record(raw["frame"], replay_actor_records(ctx["world"]), state.id_map))
        if state.crash_frame is None and ctx["buffer"].drain("collision"):
            state.crash_frame = raw["frame"]


def advance_to_first_frame(world: Any, first_frame: int) -> None:
    """Tick the replay up to (but not including) the first recorded frame."""
    for _ in range(first_frame):
        world.tick()


def run_pass2(plan: ScenePlan, cfg: GenerationConfig, scene_dir: Path, ego_id: int) -> ReplayState:
    """
    Replay one scene and render all cameras.

    Args:
        plan:      the scene plan used in pass 1 (town, weather, ego mount).
        cfg:       generation configs.
        scene_dir: raw scene folder written by pass 1.
        ego_id:    pass-1 ego actor id.
    """
    frames = load_recorded_frames(scene_dir)
    client, world, traffic_manager, previous = setup_world(cfg.world, plan.town, plan.weather, plan.request.seed)
    sensors: list[Any] = []
    state = ReplayState()
    try:
        start_replay(client, scene_dir, cfg)
        advance_to_first_frame(world, frames[0]["frame"])
        records = replay_actor_records(world)
        state.id_map = match_replay_ids(frames[0]["actors"], records, cfg.world.replay_match_max_m)
        ego = find_ego(records, state.id_map, ego_id)
        specs = all_camera_specs(cfg.rigs, plan.ego.mount)
        parent = ego if cfg.world.lean_mode == "B" else None
        cameras = spawn_cameras(world, specs, cfg.rigs, parent)
        buffer = SensorBuffer()
        sensors = list(cameras.values()) + [attach_collision_sensor(world, ego, buffer)]
        ctx = {"world": world, "ego": ego, "cameras": cameras, "specs": specs, "buffer": buffer, "cfg": cfg,
               "scene_dir": scene_dir, "mount": plan.ego.mount, "queues": listen_cameras(cameras, cfg.world.timeout_s)}
        render_frames(ctx, frames, state)
    finally:
        for sensor in sensors:
            sensor.stop()
        destroy_actors(client, sensors)
        client.stop_replayer(False)
        restore_settings(world, traffic_manager, previous)
    write_jsonl(state.replay_frames, scene_dir / REPLAY_FRAMES_FILE)
    write_json({"crash_frame": state.crash_frame, "id_map": {str(k): v for k, v in state.id_map.items()}},
               scene_dir / REPLAY_META_FILE)
    return state
