"""
plan.py

Data containers describing a scripted scenario independently of CARLA.

All offsets are in the right-handed ego frame at the moment the scenario starts
(x forward, y left, metres; headings in radians, positive to the left; spec §4).

Behaviour kinds understood by generation/scenario_runner.py:
    constant    keep `speed_mps` along the current heading
    lateral     move sideways by `lateral_m` (left positive) over `duration_s` while keeping `speed_mps`
    turn        yaw at `yaw_rate_rps` (left positive) for `duration_s` at `speed_mps`
    open_door   open the front door on side `door_side` (+1 left, -1 right); actor stays parked
    walk        walker moves along its heading at `speed_mps`
    stop        stay still

Inputs : none
Outputs: dataclasses
Used by: generation/scenarios/*.py, generation/scenario_runner.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

TriggerKind = Literal["time", "ego_distance", "immediate"]
BehaviourKind = Literal["constant", "lateral", "turn", "open_door", "walk", "stop"]
ActorKind = Literal["vehicle", "door_car", "motorcycle", "bicycle", "walker"]


@dataclass(frozen=True)
class Trigger:
    """When the behaviour starts: at `value` seconds, or when the ego is within `value` metres."""

    kind: TriggerKind
    value: float = 0.0


@dataclass(frozen=True)
class Behaviour:
    """What the actor does once triggered (kinds listed in the module docstring)."""

    kind: BehaviourKind
    speed_mps: float = 0.0
    lateral_m: float = 0.0
    yaw_rate_rps: float = 0.0
    duration_s: float = 0.0
    door_side: int = 0


@dataclass(frozen=True)
class ScriptedActor:
    """
    One scripted actor.

    Attributes:
        name:           label used in events (e.g. "cutter").
        kind:           blueprint pool (configs/carla/traffic.yaml: scenario_blueprints).
        offset_x_m:     spawn position ahead of the ego, metres (ego frame).
        offset_y_m:     spawn position left of the ego, metres (ego frame).
        heading_rad:    spawn heading relative to the ego, radians (left positive).
        speed_mps:      speed before the trigger, m/s.
        trigger:        when the behaviour starts.
        behaviour:      what happens after the trigger.
    """

    name: str
    kind: ActorKind
    offset_x_m: float
    offset_y_m: float
    heading_rad: float
    speed_mps: float
    trigger: Trigger
    behaviour: Behaviour


@dataclass(frozen=True)
class ScenarioPlan:
    """Ego speed plus the scripted actors of one scenario instance."""

    scenario_type: str
    ego_speed_mps: float
    actors: tuple[ScriptedActor, ...] = field(default_factory=tuple)


def side_sign(side: str) -> float:
    """+1 for 'left', -1 for 'right' (ego frame y axis points left)."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return 1.0 if side == "left" else -1.0
