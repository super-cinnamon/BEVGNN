"""
scene_plan.py

Every random per-scene choice, made up front from one seed (spec §5.3): town, weather,
time of day, traffic density, ego blueprint and mount, scenario parameters and plan.
Pure, so a scene can be re-planned exactly from its seed. Also assembles scene_meta.json.

Inputs : SceneRequest, GenerationConfig, ScenarioConfig, SplitsConfig
Outputs: ScenePlan; scene_meta dict (keys: common.raw_format.RAW_SCENE_META_KEYS)
Used by: generation/generate_scene.py, generation/pass1_simulate.py, generation/pass2_render.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ptw_risk.common.dataset_config import SplitsConfig
from ptw_risk.common.seeding import make_rng
from ptw_risk.generation.config_schema import GenerationConfig, ScenarioConfig
from ptw_risk.generation.ego_spawner import EgoChoice, choose_ego
from ptw_risk.generation.params import choose, sample_scenario_params, time_of_day_of_preset
from ptw_risk.generation.scenarios import plan_for
from ptw_risk.generation.scenarios.plan import ScenarioPlan

SPLITS = ("train", "val", "test")
MPS_TO_KMH = 3.6


@dataclass(frozen=True)
class SceneRequest:
    """What to generate: one scene of a scenario type for a split, from a seed."""

    scene_name: str
    scenario_type: str
    split: str
    seed: int


@dataclass(frozen=True)
class ScenePlan:
    """All per-scene random choices."""

    request: SceneRequest
    town: str
    weather: str
    time_of_day: str
    density: str
    ego: EgoChoice
    params: dict[str, Any]
    scenario: ScenarioPlan
    duration_s: float

    def ego_speed_kmh(self) -> float:
        """Ego desired speed: the scenario's ego speed (all scenario types define one)."""
        return self.scenario.ego_speed_mps * MPS_TO_KMH


def towns_for_split(split: str, towns: list[str], splits: SplitsConfig) -> list[str]:
    """Held-out towns for 'test', all other towns for 'train' / 'val'."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test":
        return [t for t in towns if t in splits.held_out_towns]
    return [t for t in towns if t not in splits.held_out_towns]


def plan_scene(request: SceneRequest, cfg: GenerationConfig, scenario_cfg: ScenarioConfig,
               splits: SplitsConfig) -> ScenePlan:
    """
    Make every random choice of a scene from its seed (same seed -> same plan).

    The draw order is fixed: town, weather, density, ego, scenario parameters.
    """
    rng: np.random.Generator = make_rng(request.seed)
    town = choose(towns_for_split(request.split, cfg.world.towns, splits), rng)
    weather = choose(cfg.weather.presets[request.split], rng)
    density = choose(scenario_cfg.densities, rng)
    ego = choose_ego(cfg.ego, rng)
    params = sample_scenario_params(scenario_cfg, rng)
    return ScenePlan(request=request, town=town, weather=weather,
                     time_of_day=time_of_day_of_preset(weather, cfg.weather.time_of_day_keywords,
                                                       cfg.weather.default_time_of_day),
                     density=density, ego=ego, params=params,
                     scenario=plan_for(request.scenario_type, params), duration_s=scenario_cfg.duration_s)


def rig_meta(cfg: GenerationConfig) -> dict[str, Any]:
    """Rig block of scene_meta: the dash360 face size and face rotations (CARLA degrees)."""
    rig = cfg.rigs.rigs["dash360"]
    faces = {name: {"pitch": f.pitch_deg, "yaw": f.yaw_deg, "roll": f.roll_deg} for name, f in rig.faces.items()}
    return {"name": "dash360", "face_size_px": rig.width_px, "faces": faces}


def build_scene_meta(plan: ScenePlan, cfg: GenerationConfig, ego_actor_id: int,
                     crash_frame: Optional[int], generator_commit: str) -> dict[str, Any]:
    """scene_meta.json content (keys: common.raw_format.RAW_SCENE_META_KEYS, plus scenario params)."""
    return {
        "scene_name": plan.request.scene_name, "town": plan.town, "weather": plan.weather,
        "time_of_day": plan.time_of_day, "traffic_density": plan.density, "seed": plan.request.seed,
        "scenario_type": plan.request.scenario_type, "carla_version": cfg.world.carla_version,
        "generator_commit": generator_commit, "fixed_delta_seconds": cfg.world.fixed_delta_seconds,
        "two_pass": cfg.world.two_pass,
        "ego": {"actor_id": int(ego_actor_id), "blueprint": plan.ego.blueprint, "mount": plan.ego.mount.to_raw()},
        "rig": rig_meta(cfg), "crash_frame": crash_frame,
        "split": plan.request.split, "lean_mode": cfg.world.lean_mode, "scenario_params": plan.params,
    }
