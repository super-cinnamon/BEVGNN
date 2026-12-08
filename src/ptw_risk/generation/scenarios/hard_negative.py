"""
hard_negative.py

Hard negatives (spec §5.2, §19.5): 1-3 agents moving alongside the ego at its speed,
1-3 m away, with no conflict (walkers stand 1-3 m from the path instead). They teach "close is not risky" and test near-ego recall.

Inputs : sampled parameters (configs/carla/scenarios/hard_negative.yaml)
Outputs: ScenarioPlan
Used by: generation/scenarios/__init__.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger

# Agents alternate sides (left, right, left, ...); agents on the same side are separated
# along x by `spacing_m` so that they do not overlap.
SIDE_PATTERN = (1.0, -1.0)
ALONG_SPACING_STEPS = (0.0, 1.0, -1.0)


def companion(index: int, params: dict[str, Any]) -> ScriptedActor:
    """The `index`-th companion agent, parallel to the ego at the ego speed."""
    side = SIDE_PATTERN[index % len(SIDE_PATTERN)]
    along = params["along_m"] + params["spacing_m"] * ALONG_SPACING_STEPS[index % len(ALONG_SPACING_STEPS)]
    kind = params["agent_kind"]
    # Walkers cannot keep up with the ego: they stand 1-3 m from its path as it passes.
    speed = 0.0 if kind == "walker" else params["ego_speed_mps"]
    behaviour = Behaviour("stop") if kind == "walker" else Behaviour("constant", speed_mps=speed)
    return ScriptedActor(name=f"companion_{index}", kind=kind, offset_x_m=along,
                         offset_y_m=side * params["lateral_m"], heading_rad=0.0,
                         speed_mps=speed, trigger=Trigger("immediate"), behaviour=behaviour)


def plan_scenario(params: dict[str, Any]) -> ScenarioPlan:
    """Build the hard-negative plan with `n_agents` companions."""
    actors = tuple(companion(i, params) for i in range(int(params["n_agents"])))
    return ScenarioPlan("hard_negative", params["ego_speed_mps"], actors)
