"""
near_miss.py

Near-miss variants: a crossing that clears the ego path `miss_margin_s` before the ego
arrives, or a cut-in that stops half-way (lateral move of half a lane).

Inputs : sampled parameters (configs/carla/scenarios/near_miss.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.crossing import crossing_start
from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger, side_sign

# A near-miss cut-in only moves half a lane towards the ego.
CUT_IN_LANE_FRACTION = 0.5


def plan_crossing(params: dict[str, Any]) -> ScriptedActor:
    """Crosser that arrives `miss_margin_s` *before* the ego (negative time offset)."""
    x, y, heading = crossing_start(params["ego_speed_mps"], params["conflict_ahead_m"],
                                   params["crosser_speed_mps"], -params["miss_margin_s"], params["side"])
    return ScriptedActor(name="crosser", kind="vehicle", offset_x_m=x, offset_y_m=y, heading_rad=heading,
                         speed_mps=params["crosser_speed_mps"], trigger=Trigger("immediate"),
                         behaviour=Behaviour("constant", speed_mps=params["crosser_speed_mps"]))


def plan_partial_cut_in(params: dict[str, Any]) -> ScriptedActor:
    """Car from the adjacent lane that moves only part of a lane towards the ego."""
    sign = side_sign(params["side"])
    lateral = -sign * CUT_IN_LANE_FRACTION * params["lane_width_m"]
    return ScriptedActor(name="cutter", kind="vehicle", offset_x_m=params["gap_ahead_m"],
                         offset_y_m=sign * params["lane_width_m"], heading_rad=0.0,
                         speed_mps=params["ego_speed_mps"], trigger=Trigger("time", params["trigger_time_s"]),
                         behaviour=Behaviour("lateral", speed_mps=params["ego_speed_mps"], lateral_m=lateral,
                                             duration_s=params["manoeuvre_s"]))


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the near-miss plan for the sampled `variant`."""
    variants = {"crossing": plan_crossing, "cut_in": plan_partial_cut_in}
    if params["variant"] not in variants:
        raise ValueError(f"unknown near_miss variant {params['variant']!r}")
    return ScenarioPlan("near_miss", params["ego_speed_mps"], (variants[params["variant"]](params),))
