"""
generate_scene.py

Top level of the generation task: plans a scene from its seed, runs pass 1, then (in
two-pass mode) pass 2 and the replay check (spec §5.1). With `world.two_pass: false`,
pass 1 renders the cameras itself (single-pass fallback).

Inputs : scenario type, split, number of scenes, first seed, configs, paths
Outputs: raw scene folders under paths.raw_root; list of SceneOutcome
Used by: scripts/generate.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.dataset_config import load_splits
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import GenerationConfig, load_scenario_config
from ptw_risk.generation.git_info import generator_commit
from ptw_risk.generation.pass1_simulate import run_pass1
from ptw_risk.generation.pass2_render import run_pass2
from ptw_risk.generation.replay_check import check_replay
from ptw_risk.generation.scene_plan import SceneRequest, plan_scene

log = get_logger(__name__)


@dataclass(frozen=True)
class SceneOutcome:
    """Summary of one generated scene."""

    scene_name: str
    scene_dir: Path
    crash_frame: Optional[int]
    n_frames: int
    replay_passed: Optional[bool]


def scene_name_for(scenario_type: str, split: str, seed: int) -> str:
    """Deterministic scene name, e.g. 'cut_in_train_000042'."""
    return f"{scenario_type}_{split}_{seed:06d}"


def scene_requests(scenario_type: str, split: str, n_scenes: int, first_seed: int) -> list[SceneRequest]:
    """One request per seed in [first_seed, first_seed + n_scenes)."""
    return [SceneRequest(scene_name_for(scenario_type, split, seed), scenario_type, split, seed)
            for seed in range(first_seed, first_seed + n_scenes)]


def generate_scene(request: SceneRequest, cfg: GenerationConfig, raw_root: Path, commit: str) -> SceneOutcome:
    """Plan and generate one scene (pass 1, then pass 2 + replay check in two-pass mode)."""
    plan = plan_scene(request, cfg, load_scenario_config(request.scenario_type), load_splits())
    scene_dir = raw_root / request.scene_name
    log.info("scene %s: %s, %s, %s traffic, ego %s", request.scene_name, plan.town, plan.weather,
             plan.density, plan.ego.blueprint)
    result = run_pass1(plan, cfg, scene_dir, commit)
    replay_passed = None
    if cfg.world.two_pass:
        run_pass2(plan, cfg, scene_dir, result.ego_actor_id)
        replay_passed = check_replay(scene_dir, cfg.world).passed
    return SceneOutcome(request.scene_name, scene_dir, result.crash_frame, result.n_frames, replay_passed)


def generate_scenes(scenario_type: str, split: str, n_scenes: int, first_seed: int,
                    cfg: GenerationConfig, paths: PathsConfig) -> list[SceneOutcome]:
    """
    Generate `n_scenes` scenes of one scenario type for one split.

    Args:
        scenario_type: name of a file in configs/carla/scenarios/.
        split:         'train', 'val' or 'test'.
        n_scenes:      number of scenes.
        first_seed:    seed of the first scene; seeds are consecutive.
        cfg:           generation configs.
        paths:         project paths (raw_root).
    """
    commit = generator_commit()
    write_run_config({"generation": cfg, "scenario": load_scenario_config(scenario_type)},
                     paths.raw_root / f"_runs/{scenario_type}_{split}_{first_seed:06d}")
    outcomes = [generate_scene(r, cfg, paths.raw_root, commit)
                for r in scene_requests(scenario_type, split, n_scenes, first_seed)]
    failed = [o.scene_name for o in outcomes if o.replay_passed is False]
    if failed:
        log.error("replay check failed for %d scenes: %s (consider world.two_pass: false)", len(failed), failed)
    return outcomes
