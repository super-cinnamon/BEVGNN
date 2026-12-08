"""
cut_in.py

Cut-in: a car in the adjacent lane, `gap_ahead_m` ahead of the PTW, moves into the ego
lane at `trigger_time_s` over `manoeuvre_s` seconds.

Inputs : sampled parameters (configs/carla/scenarios/cut_in.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger, side_sign


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the cut-in plan from sampled parameters."""
    sign = side_sign(params["side"])
    speed = params["ego_speed_mps"] + params["speed_delta_mps"]
    cutter = ScriptedActor(
        name="cutter", kind="vehicle",
        offset_x_m=params["gap_ahead_m"], offset_y_m=sign * params["lane_width_m"], heading_rad=0.0,
        speed_mps=speed,
        trigger=Trigger("time", params["trigger_time_s"]),
        # Moving towards the ego lane is the opposite direction of the side it starts on.
        behaviour=Behaviour("lateral", speed_mps=speed, lateral_m=-sign * params["lane_width_m"],
                            duration_s=params["manoeuvre_s"]),
    )
    return ScenarioPlan("cut_in", params["ego_speed_mps"], (cutter,))
