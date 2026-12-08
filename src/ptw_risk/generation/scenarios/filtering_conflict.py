"""
filtering_conflict.py

Filtering conflict: the PTW filters between two slow queues; one queued vehicle drifts
sideways into the gap.

Inputs : sampled parameters (configs/carla/scenarios/filtering_conflict.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger, side_sign


def queue_vehicle(name: str, x_m: float, y_m: float, speed_mps: float) -> ScriptedActor:
    """A queued vehicle moving straight at `speed_mps`."""
    return ScriptedActor(name=name, kind="vehicle", offset_x_m=x_m, offset_y_m=y_m, heading_rad=0.0,
                         speed_mps=speed_mps, trigger=Trigger("immediate"),
                         behaviour=Behaviour("constant", speed_mps=speed_mps))


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the filtering plan: one queue vehicle each side, plus the drifter."""
    sign = side_sign(params["side"])
    half_gap, speed = params["half_gap_m"], params["queue_speed_mps"]
    drifter = ScriptedActor(
        name="drifter", kind="vehicle", offset_x_m=params["drifter_ahead_m"], offset_y_m=sign * half_gap,
        heading_rad=0.0, speed_mps=speed, trigger=Trigger("time", params["trigger_time_s"]),
        behaviour=Behaviour("lateral", speed_mps=speed, lateral_m=-sign * params["drift_m"],
                            duration_s=params["manoeuvre_s"]),
    )
    left = queue_vehicle("queue_left", 0.0, half_gap, speed)
    right = queue_vehicle("queue_right", 0.0, -half_gap, speed)
    return ScenarioPlan("filtering_conflict", params["ego_speed_mps"], (left, right, drifter))
