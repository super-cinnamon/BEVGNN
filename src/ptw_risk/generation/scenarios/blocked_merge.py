"""
blocked_merge.py

Blocked merge: a stopped vehicle blocks the ego lane ahead while traffic flows in the
adjacent lane, so the PTW must merge into a moving stream.

Inputs : sampled parameters (configs/carla/scenarios/blocked_merge.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger, side_sign


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the blocked-merge plan from sampled parameters."""
    sign = side_sign(params["side"])
    blocker = ScriptedActor(
        name="blocker", kind="vehicle", offset_x_m=params["blocker_ahead_m"], offset_y_m=0.0, heading_rad=0.0,
        speed_mps=0.0, trigger=Trigger("immediate"), behaviour=Behaviour("stop"),
    )
    flow = ScriptedActor(
        name="flow", kind="vehicle", offset_x_m=params["flow_start_m"], offset_y_m=sign * params["lane_width_m"],
        heading_rad=0.0, speed_mps=params["flow_speed_mps"], trigger=Trigger("immediate"),
        behaviour=Behaviour("constant", speed_mps=params["flow_speed_mps"]),
    )
    return ScenarioPlan("blocked_merge", params["ego_speed_mps"], (blocker, flow))
