"""
pedestrian_step_out.py

Pedestrian step-out: a pedestrian on the kerb (`side`) walks across the PTW's lane when the
ego comes within `trigger_distance_m`.

Inputs : sampled parameters (configs/carla/scenarios/pedestrian_step_out.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger, side_sign


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the step-out plan from sampled parameters."""
    sign = side_sign(params["side"])
    # A pedestrian on the left kerb walks to the right (heading -pi/2) and vice versa.
    heading = -sign * np.pi / 2.0
    walker = ScriptedActor(
        name="pedestrian", kind="walker",
        offset_x_m=params["distance_ahead_m"], offset_y_m=sign * params["kerb_offset_m"], heading_rad=heading,
        speed_mps=0.0,
        trigger=Trigger("ego_distance", params["trigger_distance_m"]),
        behaviour=Behaviour("walk", speed_mps=params["walk_speed_mps"]),
    )
    return ScenarioPlan("pedestrian_step_out", params["ego_speed_mps"], (walker,))
