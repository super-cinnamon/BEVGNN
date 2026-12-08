"""
config_schema.py

Typed configuration of the generation task: configs/carla/{world,rigs,ego,traffic,weather}.yaml
and configs/carla/scenarios/<type>.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: every module of generation/, scripts/generate.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class WorldConfig:
    """configs/carla/world.yaml."""

    carla_version: str
    host: str
    port: int
    tm_port: int
    timeout_s: float
    sync_mode: bool
    fixed_delta_seconds: float
    towns: list[str]
    disable_parked_vehicles: bool
    two_pass: bool
    replay_max_dev_m: float
    replay_max_crash_dt_s: float
    replay_time_factor: float
    replay_match_max_m: float
    post_crash_s: float
    drop_first_frames: int
    settle_ticks: int
    lean_mode: Literal["B", "A_prime"]
    gravity_mps2: float


@dataclass(frozen=True)
class FaceConfig:
    """One camera of a rig; angles in CARLA convention (degrees)."""

    channel: str
    pitch_deg: float
    yaw_deg: float
    roll_deg: float


@dataclass(frozen=True)
class RigConfig:
    """One camera rig (dash360 cube or bike_dash)."""

    mount: Literal["dash360_mount", "fixed"]
    fixed_location_m: list[float]
    fov_deg: float
    width_px: int
    height_px: int
    sensor_types: list[Literal["rgb", "instance"]]
    faces: dict[str, FaceConfig]


@dataclass(frozen=True)
class RigsConfig:
    """configs/carla/rigs.yaml."""

    enabled: list[str]
    rgb_attributes: dict[str, str]
    image_jpeg_quality: int
    rigs: dict[str, RigConfig]


@dataclass(frozen=True)
class MountConfig:
    """Rig centre relative to the ego actor origin, CARLA convention, metres."""

    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class JitterConfig:
    """Half-widths of the uniform per-scene mount jitter."""

    x_m: float
    y_m: float
    z_m: float
    pitch_deg: float
    yaw_deg: float
    roll_deg: float


@dataclass(frozen=True)
class EgoConfig:
    """configs/carla/ego.yaml."""

    role_name: str
    blueprints: list[str]
    mounts: dict[str, MountConfig]
    mount_jitter: JitterConfig
    target_speed_kmh: tuple[float, float]
    ignore_lights_pct: float


@dataclass(frozen=True)
class DensityConfig:
    """Background actor counts for one traffic density level."""

    vehicles: int
    walkers: int
    parked: int
    ptw_fraction: float


@dataclass(frozen=True)
class TrafficConfig:
    """configs/carla/traffic.yaml."""

    densities: dict[str, DensityConfig]
    global_distance_to_leading_m: float
    speed_difference_pct: float
    walker_cross_fraction: float
    walker_run_fraction: float
    walker_speed_mps: tuple[float, float]
    parked_lateral_offset_m: float
    role_names: dict[str, str]
    scenario_blueprints: dict[str, list[str]]
    spawn_lift_m: float


@dataclass(frozen=True)
class WeatherConfig:
    """configs/carla/weather.yaml."""

    presets: dict[str, list[str]]
    time_of_day_keywords: dict[str, str]
    default_time_of_day: str


@dataclass(frozen=True)
class ParamSpec:
    """A scenario parameter: uniform in [min, max], or one of `choices`."""

    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[list[Any]] = None


@dataclass(frozen=True)
class ScenarioConfig:
    """configs/carla/scenarios/<type>.yaml."""

    scenario_type: str
    duration_s: float
    densities: list[str]
    params: dict[str, ParamSpec]


@dataclass(frozen=True)
class GenerationConfig:
    """All generation configs together."""

    world: WorldConfig
    rigs: RigsConfig
    ego: EgoConfig
    traffic: TrafficConfig
    weather: WeatherConfig


def load_generation_config(carla_dir: str = "carla") -> GenerationConfig:
    """
    Load world, rigs, ego, traffic and weather configs.

    Args:
        carla_dir: folder relative to configs/ (default "carla").

    Returns:
        GenerationConfig.
    """
    return GenerationConfig(
        world=load_config(f"{carla_dir}/world.yaml", WorldConfig),
        rigs=load_config(f"{carla_dir}/rigs.yaml", RigsConfig),
        ego=load_config(f"{carla_dir}/ego.yaml", EgoConfig),
        traffic=load_config(f"{carla_dir}/traffic.yaml", TrafficConfig),
        weather=load_config(f"{carla_dir}/weather.yaml", WeatherConfig),
    )


def load_scenario_config(scenario_type: str, carla_dir: str = "carla") -> ScenarioConfig:
    """Load configs/<carla_dir>/scenarios/<scenario_type>.yaml."""
    return load_config(f"{carla_dir}/scenarios/{scenario_type}.yaml", ScenarioConfig)
