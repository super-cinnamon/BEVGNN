"""
right_hook.py

Right hook: a car passing the PTW on its left turns right across the PTW's path
(right-hand traffic).

Inputs : sampled parameters (configs/carla/scenarios/right_hook.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the right-hook plan from sampled parameters."""
    speed = params["ego_speed_mps"] + params["speed_delta_mps"]
    turner = ScriptedActor(
        name="turner", kind="vehicle",
        offset_x_m=params["start_ahead_m"], offset_y_m=params["lateral_offset_m"], heading_rad=0.0,
        speed_mps=speed,
        trigger=Trigger("time", params["trigger_time_s"]),
        # Right turn = negative yaw rate in the right-handed frame.
        behaviour=Behaviour("turn", speed_mps=speed, yaw_rate_rps=-params["turn_rate_rps"],
                            duration_s=params["turn_s"]),
    )
    return ScenarioPlan("right_hook", params["ego_speed_mps"], (turner,))
