"""
pass1_simulate.py

Pass 1 of generation (spec §5.1): runs the scenario with physics and no cameras, and
stores the CARLA recorder log, frames.jsonl.gz (every actor, every tick), events.json,
collisions.jsonl and scene_meta.json. In single-pass mode (world.two_pass = false) it
also attaches the cameras and writes the images directly.

Inputs : ScenePlan, GenerationConfig, scene output folder
Outputs: raw scene folder (common/raw_format.py); Pass1Result
Used by: generation/generate_scene.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ptw_risk.common.geometry.carla_frames import carla_angular_velocity_to_rh
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.seeding import make_rng
from ptw_risk.generation import recorder
from ptw_risk.generation.camera_output import carla_image_to_bgra, write_camera_frame
from ptw_risk.generation.config_schema import GenerationConfig
from ptw_risk.generation.ego_spawner import spawn_ego, start_ego_autopilot
from ptw_risk.generation.lean_pose import lean_angle_rad
from ptw_risk.generation.rig_builder import all_camera_specs, spawn_cameras
from ptw_risk.generation.scenario_runner import ScriptedActorState, spawn_scripted_actors, update_scripted_actors
from ptw_risk.generation.scene_plan import ScenePlan, build_scene_meta
from ptw_risk.generation.sensors import SensorBuffer, attach_collision_sensor, attach_imu, listen_cameras
from ptw_risk.generation.stop_conditions import is_scene_done, max_ticks, should_record
from ptw_risk.generation.traffic_spawner import destroy_actors, spawn_traffic
from ptw_risk.generation.world_setup import restore_settings, setup_world

log = get_logger(__name__)

# Seed offset so traffic draws differ from the scene-plan draws made with the same seed.
TRAFFIC_SEED_OFFSET = 1


@dataclass
class Pass1Result:
    """Outcome of pass 1."""

    ego_actor_id: int
    crash_frame: Optional[int]
    n_frames: int


@dataclass
class Pass1Context:
    """Handles used by the tick loop."""

    world: Any
    ego: Any
    scripted: list[ScriptedActorState]
    buffer: SensorBuffer
    writer: recorder.SceneWriter
    cfg: GenerationConfig
    role_names: dict[str, str]
    ego_mount: Any = None
    camera_queues: dict = field(default_factory=dict)
    crash_frame: Optional[int] = None
    crash_t_s: Optional[float] = None


def ego_lean_rad(ego: Any, gravity_mps2: float) -> float:
    """Kinematic lean of the ego from its CARLA velocity and angular velocity (option B metadata)."""
    velocity = ego.get_velocity()
    speed = float(np.hypot(velocity.x, velocity.y))
    omega = ego.get_angular_velocity()
    yaw_rate = carla_angular_velocity_to_rh(omega.x, omega.y, omega.z)[2]
    return lean_angle_rad(speed, yaw_rate, gravity_mps2)


def snapshot_actors(world: Any, role_names: dict[str, str]) -> list[dict[str, Any]]:
    """Raw objects of every vehicle and walker in the world (no radius limit)."""
    actors = list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.*"))
    return [recorder.actor_to_raw(a, recorder.actor_role(a, role_names)) for a in actors]


def handle_collisions(ctx: Pass1Context, frame: int, t_s: float) -> None:
    """Drain collision events into collisions + events; remember the first ego crash."""
    for event in ctx.buffer.drain("collision"):
        raw = recorder.collision_to_raw(event, frame, t_s)
        ctx.writer.collisions.append(raw)
        ctx.writer.events.append({"type": "collision", "frame": frame, "t_s": t_s,
                                  "participants": [raw["actor_id"], raw["other_id"]], "source": "script"})
        if ctx.crash_frame is None:
            ctx.crash_frame, ctx.crash_t_s = frame, t_s
            log.info("ego collision at frame %d (t = %.1f s)", frame, t_s)


def record_frame(ctx: Pass1Context, frame: int, t_s: float) -> None:
    """Write the raw frame (and, in single-pass mode, the camera images) of one tick."""
    imu_data = ctx.buffer.latest("imu")
    imu = recorder.imu_to_raw(imu_data) if imu_data is not None else None
    ego_block = recorder.ego_to_raw(ctx.ego.id, ctx.ego.get_control(), imu,
                                    ego_lean_rad(ctx.ego, ctx.cfg.world.gravity_mps2))
    ctx.writer.write_frame(recorder.frame_to_raw(frame, t_s, snapshot_actors(ctx.world, ctx.role_names), ego_block))


def write_single_pass_images(ctx: Pass1Context, frame: int, world_frame: int) -> None:
    """Single-pass mode: write every camera image of this tick (ids already match pass 1)."""
    for (channel, sensor_type), frame_queue in ctx.camera_queues.items():
        bgra = carla_image_to_bgra(frame_queue.wait_for(world_frame))
        write_camera_frame(ctx.writer.scene_dir, channel, sensor_type, frame, bgra, None,
                           ctx.cfg.rigs.image_jpeg_quality)


def run_ticks(ctx: Pass1Context, duration_s: float) -> int:
    """
    Main loop: command scripted actors, tick, collect collisions, record, stop when done.

    Returns:
        number of ticks run.
    """
    world_cfg = ctx.cfg.world
    dt = world_cfg.fixed_delta_seconds
    tick = 0
    for tick in range(max_ticks(duration_s, world_cfg.post_crash_s, dt)):
        t_s = tick * dt
        ctx.writer.events.extend(update_scripted_actors(ctx.scripted, ctx.ego, tick, t_s))
        world_frame = ctx.world.tick()
        handle_collisions(ctx, tick, t_s)
        if should_record(tick, world_cfg.drop_first_frames):
            record_frame(ctx, tick, t_s)
            if ctx.camera_queues:
                write_single_pass_images(ctx, tick, world_frame)
        if is_scene_done(t_s, duration_s, ctx.crash_t_s, world_cfg.post_crash_s):
            break
    return tick + 1


def settle(world: Any, n_ticks: int) -> None:
    """Tick a few times so spawned actors land and controllers start."""
    for _ in range(n_ticks):
        world.tick()


def spawn_everything(world: Any, traffic_manager: Any, plan: ScenePlan,
                     cfg: GenerationConfig) -> tuple[Any, list[Any], list[ScriptedActorState]]:
    """Spawn the ego (autopilot), background traffic and scripted actors."""
    rng = make_rng(plan.request.seed + TRAFFIC_SEED_OFFSET)
    ego = spawn_ego(world, plan.ego, cfg.ego, rng)
    start_ego_autopilot(ego, traffic_manager, plan.ego_speed_kmh(), cfg.ego)
    traffic = spawn_traffic(world, traffic_manager, plan.density, cfg.traffic, rng)
    settle(world, cfg.world.settle_ticks)
    scripted = spawn_scripted_actors(world, ego, plan.scenario, cfg.traffic, rng)
    return ego, traffic.all_actors(), scripted


def attach_sensors(ctx: Pass1Context, sensors: list[Any]) -> None:
    """Collision + IMU sensors; cameras too in single-pass mode."""
    sensors.append(attach_collision_sensor(ctx.world, ctx.ego, ctx.buffer))
    sensors.append(attach_imu(ctx.world, ctx.ego, ctx.buffer, ctx.cfg.world.fixed_delta_seconds))
    if not ctx.cfg.world.two_pass:
        cameras = spawn_cameras(ctx.world, all_camera_specs(ctx.cfg.rigs, ctx.ego_mount), ctx.cfg.rigs, ctx.ego)
        sensors.extend(cameras.values())
        ctx.camera_queues = listen_cameras(cameras, ctx.cfg.world.timeout_s)


def run_pass1(plan: ScenePlan, cfg: GenerationConfig, scene_dir: Path, generator_commit: str) -> Pass1Result:
    """
    Simulate one scene and write its raw pass-1 output.

    Args:
        plan:             all per-scene choices.
        cfg:              generation configs.
        scene_dir:        <raw_root>/<scene_name>.
        generator_commit: recorded in scene_meta.json.
    """
    client, world, traffic_manager, previous = setup_world(cfg.world, plan.town, plan.weather, plan.request.seed)
    owned: list[Any] = []
    sensors: list[Any] = []
    try:
        ego, background, scripted = spawn_everything(world, traffic_manager, plan, cfg)
        owned = background + [s.actor for s in scripted] + [ego]
        ctx = Pass1Context(world, ego, scripted, SensorBuffer(), recorder.SceneWriter(scene_dir), cfg,
                           cfg.traffic.role_names, ego_mount=plan.ego.mount)
        attach_sensors(ctx, sensors)
        recorder.start_carla_recorder(client, scene_dir)
        ctx.writer.open()
        n_ticks = run_ticks(ctx, plan.duration_s)
    finally:
        client.stop_recorder()
        for sensor in sensors:
            sensor.stop()
        destroy_actors(client, sensors + owned)
        restore_settings(world, traffic_manager, previous)
    ctx.writer.close(build_scene_meta(plan, cfg, ego.id, ctx.crash_frame, generator_commit))
    return Pass1Result(ego.id, ctx.crash_frame, n_ticks)
