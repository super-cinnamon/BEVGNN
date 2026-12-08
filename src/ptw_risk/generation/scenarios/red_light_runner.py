"""
red_light_runner.py

Red-light runner: a vehicle crosses the PTW's path from the side, timed to arrive at the
conflict point `time_offset_s` after the ego (0 = collision course).

Inputs : sampled parameters (configs/carla/scenarios/red_light_runner.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.crossing import crossing_start
from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the red-light-runner plan from sampled parameters."""
    x, y, heading = crossing_start(params["ego_speed_mps"], params["conflict_ahead_m"],
                                   params["crosser_speed_mps"], params["time_offset_s"], params["side"])
    runner = ScriptedActor(
        name="runner", kind="vehicle", offset_x_m=x, offset_y_m=y, heading_rad=heading,
        speed_mps=params["crosser_speed_mps"],
        trigger=Trigger("immediate"),
        behaviour=Behaviour("constant", speed_mps=params["crosser_speed_mps"]),
    )
    return ScenarioPlan("red_light_runner", params["ego_speed_mps"], (runner,))
