"""
scenarios

One module per scenario type (spec §5.2). Each module exposes
`plan_scenario(params: dict) -> ScenarioPlan`, a pure function turning sampled parameters
into scripted actors (ego-frame offsets, triggers, behaviours). The CARLA side lives in
generation/scenario_runner.py. `PLANNERS` maps scenario_type -> planner.
"""
from __future__ import annotations

from typing import Any, Callable

from ptw_risk.generation.scenarios import (blocked_merge, cut_in, door_opening, filtering_conflict, hard_negative,
                                           near_miss, pedestrian_step_out, red_light_runner, right_hook)
from ptw_risk.generation.scenarios.plan import ScenarioPlan

PLANNERS: dict[str, Callable[[dict[str, Any]], ScenarioPlan]] = {
    "cut_in": cut_in.plan_scenario,
    "door_opening": door_opening.plan_scenario,
    "pedestrian_step_out": pedestrian_step_out.plan_scenario,
    "right_hook": right_hook.plan_scenario,
    "red_light_runner": red_light_runner.plan_scenario,
    "blocked_merge": blocked_merge.plan_scenario,
    "filtering_conflict": filtering_conflict.plan_scenario,
    "near_miss": near_miss.plan_scenario,
    "hard_negative": hard_negative.plan_scenario,
}


def plan_for(scenario_type: str, params: dict[str, Any]) -> ScenarioPlan:
    """Plan a scenario of the given type (raises KeyError for an unknown type)."""
    if scenario_type not in PLANNERS:
        raise KeyError(f"unknown scenario type {scenario_type!r}; known: {sorted(PLANNERS)}")
    return PLANNERS[scenario_type](params)
