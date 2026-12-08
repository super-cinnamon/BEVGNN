"""
door_opening.py

Door opening: a parked car on the right kerb opens its driver-side (left) door into the
PTW's path when the ego comes within `trigger_distance_m`.

Inputs : sampled parameters (configs/carla/scenarios/door_opening.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger

# The car is parked on the right kerb, so its door facing the traffic is its left door.
DOOR_SIDE_LEFT = 1


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the door-opening plan from sampled parameters."""
    parked = ScriptedActor(
        name="door_car", kind="door_car",
        offset_x_m=params["distance_ahead_m"], offset_y_m=-params["lateral_offset_m"], heading_rad=0.0,
        speed_mps=0.0,
        trigger=Trigger("ego_distance", params["trigger_distance_m"]),
        behaviour=Behaviour("open_door", door_side=DOOR_SIDE_LEFT),
    )
    return ScenarioPlan("door_opening", params["ego_speed_mps"], (parked,))
