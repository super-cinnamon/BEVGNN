"""
ego_spawner.py

Chooses and spawns the ego PTW (spec §5.2, §19.5): a motorcycle or scooter blueprint,
its per-model dash360 mount from configs/carla/ego.yaml, plus per-scene mount jitter
(dash360 only). The actual mount is recorded in scene_meta.json.

Inputs : EgoConfig, seeded generator, CARLA world / traffic manager
Outputs: EgoChoice (pure), spawned ego actor
Used by: generation/pass1_simulate.py, generation/rig_builder.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import EgoConfig, JitterConfig, MountConfig
from ptw_risk.generation.params import choose

log = get_logger(__name__)


@dataclass(frozen=True)
class EgoMount:
    """Actual dash360 mount relative to the ego actor, CARLA convention (metres, degrees)."""

    x_m: float
    y_m: float
    z_m: float
    pitch_deg: float
    yaw_deg: float
    roll_deg: float

    def to_raw(self) -> dict[str, float]:
        """Raw scene_meta form {x, y, z, pitch, yaw, roll} (common/raw_format.py)."""
        return {"x": self.x_m, "y": self.y_m, "z": self.z_m,
                "pitch": self.pitch_deg, "yaw": self.yaw_deg, "roll": self.roll_deg}


@dataclass(frozen=True)
class EgoChoice:
    """Blueprint, mount and desired speed chosen for one scene."""

    blueprint: str
    mount: EgoMount
    target_speed_kmh: float


def uniform_jitter(half_width: float, rng: np.random.Generator) -> float:
    """One draw in [-half_width, +half_width] (0 when the half width is 0)."""
    return float(rng.uniform(-half_width, half_width)) if half_width > 0 else 0.0


def jittered_mount(base: MountConfig, jitter: JitterConfig, rng: np.random.Generator) -> EgoMount:
    """
    Per-scene mount: per-model base position plus uniform jitter on position and angles.

    Args:
        base:   per-model mount (metres, CARLA axes).
        jitter: half-widths of the uniform jitter.
        rng:    seeded generator.
    """
    return EgoMount(
        x_m=base.x_m + uniform_jitter(jitter.x_m, rng),
        y_m=base.y_m + uniform_jitter(jitter.y_m, rng),
        z_m=base.z_m + uniform_jitter(jitter.z_m, rng),
        pitch_deg=uniform_jitter(jitter.pitch_deg, rng),
        yaw_deg=uniform_jitter(jitter.yaw_deg, rng),
        roll_deg=uniform_jitter(jitter.roll_deg, rng),
    )


def choose_ego(cfg: EgoConfig, rng: np.random.Generator) -> EgoChoice:
    """Pick a blueprint, its jittered mount and a desired speed (pure, seeded)."""
    blueprint = choose(cfg.blueprints, rng)
    if blueprint not in cfg.mounts:
        raise KeyError(f"no mount configured for ego blueprint {blueprint!r} (configs/carla/ego.yaml)")
    mount = jittered_mount(cfg.mounts[blueprint], cfg.mount_jitter, rng)
    speed = float(rng.uniform(*cfg.target_speed_kmh))
    return EgoChoice(blueprint, mount, speed)


def spawn_ego(world: Any, choice: EgoChoice, cfg: EgoConfig, rng: np.random.Generator) -> Any:
    """
    Spawn the ego at a random map spawn point (tries points in a seeded order).

    Returns:
        The ego carla.Vehicle (role_name = cfg.role_name).
    """
    blueprint = world.get_blueprint_library().find(choice.blueprint)
    blueprint.set_attribute("role_name", cfg.role_name)
    spawn_points = world.get_map().get_spawn_points()
    for index in rng.permutation(len(spawn_points)):
        ego = world.try_spawn_actor(blueprint, spawn_points[int(index)])
        if ego is not None:
            log.info("ego %s spawned, mount %s", choice.blueprint, asdict(choice.mount))
            return ego
    raise RuntimeError("could not spawn the ego at any spawn point")


def start_ego_autopilot(ego: Any, traffic_manager: Any, speed_kmh: float, cfg: EgoConfig) -> None:
    """
    Drive the ego with the traffic manager at a desired speed.

    Args:
        speed_kmh: the scenario's ego speed when it defines one, else EgoChoice.target_speed_kmh.
    """
    ego.set_autopilot(True, traffic_manager.get_port())
    traffic_manager.set_desired_speed(ego, speed_kmh)
    traffic_manager.ignore_lights_percentage(ego, cfg.ignore_lights_pct)
