"""
scenario_runner.py

Runs one scenario (spec §5.2): spawns the scripted actors of a ScenarioPlan relative to
the ego, checks their triggers every tick, drives them kinematically (target velocity and
yaw rate) and emits trigger events (source = "script").

The kinematic command of a behaviour (`behaviour_command`) and the trigger test
(`is_triggered`) are pure and unit-tested; the CARLA calls are isolated in `spawn_*` and
`apply_*` functions.

Inputs : ScenarioPlan, TrafficConfig (blueprint pools), CARLA world, ego actor
Outputs: ScriptedActorState list; raw event objects
Used by: generation/pass1_simulate.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import TrafficConfig
from ptw_risk.generation.params import choose
from ptw_risk.generation.scenarios.plan import Behaviour, ScenarioPlan, ScriptedActor, Trigger
from ptw_risk.generation.spawn_geometry import ego_offset_to_carla, ego_relative_yaw_to_carla

log = get_logger(__name__)

SCENARIO_ROLE_NAME = "scenario"


@dataclass
class ScriptedActorState:
    """A spawned scripted actor and its trigger bookkeeping."""

    spec: ScriptedActor
    actor: Any
    trigger_t_s: Optional[float] = None
    door_opened: bool = False


@dataclass(frozen=True)
class KinematicCommand:
    """Velocity command in the actor's own right-handed frame (x forward, y left)."""

    forward_mps: float
    left_mps: float
    yaw_rate_rps: float


def is_triggered(trigger: Trigger, t_s: float, ego_distance_m: float) -> bool:
    """
    True once the trigger condition holds.

    Args:
        trigger:        trigger spec.
        t_s:            scenario time, seconds.
        ego_distance_m: current distance between the ego and the actor, metres.
    """
    if trigger.kind == "immediate":
        return True
    if trigger.kind == "time":
        return t_s >= trigger.value
    return ego_distance_m <= trigger.value


def behaviour_command(behaviour: Behaviour, elapsed_s: float) -> KinematicCommand:
    """
    Kinematic command of a triggered behaviour, `elapsed_s` after the trigger.

    'lateral' and 'turn' act during `duration_s` only, then continue straight.

    Example:
        lateral 3.5 m over 2 s at 10 m/s, elapsed 1 s -> (10, 1.75, 0).
    """
    active = elapsed_s < behaviour.duration_s
    if behaviour.kind in ("constant", "walk"):
        return KinematicCommand(behaviour.speed_mps, 0.0, 0.0)
    if behaviour.kind == "lateral":
        left = behaviour.lateral_m / behaviour.duration_s if active else 0.0
        return KinematicCommand(behaviour.speed_mps, left, 0.0)
    if behaviour.kind == "turn":
        return KinematicCommand(behaviour.speed_mps, 0.0, behaviour.yaw_rate_rps if active else 0.0)
    return KinematicCommand(0.0, 0.0, 0.0)  # stop, open_door


def command_before_trigger(spec: ScriptedActor) -> KinematicCommand:
    """Before its trigger an actor moves straight at its initial speed (0 = parked / waiting)."""
    return KinematicCommand(spec.speed_mps, 0.0, 0.0)


def command_to_carla_velocity(command: KinematicCommand, yaw_deg_carla: float) -> tuple[np.ndarray, float]:
    """
    Convert an actor-frame command to a CARLA world velocity and angular velocity.

    Args:
        command:       actor-frame command (right-handed).
        yaw_deg_carla: actor yaw, CARLA degrees.

    Returns:
        (velocity [3] m/s CARLA world, yaw rate about CARLA z in deg/s).
    """
    yaw_rh = -np.deg2rad(yaw_deg_carla)
    c, s = np.cos(yaw_rh), np.sin(yaw_rh)
    vx_rh = c * command.forward_mps - s * command.left_mps
    vy_rh = s * command.forward_mps + c * command.left_mps
    # Mirror y back to CARLA; yaw rate flips sign with the handedness (spec §4).
    return np.array([vx_rh, -vy_rh, 0.0]), float(-np.rad2deg(command.yaw_rate_rps))


def spawn_transform(spec: ScriptedActor, ego_transform: Any, lift_m: float) -> Any:
    """carla.Transform of a scripted actor placed relative to the ego's current transform."""
    import carla

    ego_loc = np.array([ego_transform.location.x, ego_transform.location.y, ego_transform.location.z])
    ego_yaw = ego_transform.rotation.yaw
    x, y, z = ego_offset_to_carla(ego_loc, ego_yaw, spec.offset_x_m, spec.offset_y_m)
    yaw = ego_relative_yaw_to_carla(ego_yaw, spec.heading_rad)
    return carla.Transform(carla.Location(x=x, y=y, z=z + lift_m), carla.Rotation(yaw=yaw))


def spawn_scripted_actors(world: Any, ego: Any, plan: ScenarioPlan, cfg: TrafficConfig,
                          rng: np.random.Generator) -> list[ScriptedActorState]:
    """Spawn every scripted actor of the plan; actors that cannot be placed are logged and skipped."""
    library = world.get_blueprint_library()
    ego_transform = ego.get_transform()
    states = []
    for spec in plan.actors:
        blueprint = library.find(choose(cfg.scenario_blueprints[spec.kind], rng))
        blueprint.set_attribute("role_name", SCENARIO_ROLE_NAME)
        actor = world.try_spawn_actor(blueprint, spawn_transform(spec, ego_transform, cfg.spawn_lift_m))
        if actor is None:
            log.warning("could not spawn scripted actor %s (%s)", spec.name, spec.kind)
            continue
        states.append(ScriptedActorState(spec, actor))
    return states


def apply_command(actor: Any, command: KinematicCommand, is_walker: bool) -> None:
    """Send a kinematic command to CARLA (walker control for walkers, target velocity otherwise)."""
    import carla

    velocity, yaw_rate_dps = command_to_carla_velocity(command, actor.get_transform().rotation.yaw)
    if is_walker:
        speed = float(np.linalg.norm(velocity))
        direction = carla.Vector3D(*(velocity / speed)) if speed > 0 else carla.Vector3D()
        actor.apply_control(carla.WalkerControl(direction=direction, speed=speed))
        return
    actor.set_target_velocity(carla.Vector3D(*velocity))
    actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, yaw_rate_dps))


def open_door(actor: Any, door_side: int) -> None:
    """Open the front door on the given side (+1 left, -1 right). VERIFY (spec §22): CARLA >= 0.9.14."""
    import carla

    actor.open_door(carla.VehicleDoor.FL if door_side > 0 else carla.VehicleDoor.FR)


def trigger_event(state: ScriptedActorState, ego_id: int, frame: int, t_s: float) -> dict[str, Any]:
    """Raw event object for a scenario trigger (common/raw_format.py events.json)."""
    return {"type": f"trigger:{state.spec.behaviour.kind}", "frame": int(frame), "t_s": float(t_s),
            "participants": [int(state.actor.id), int(ego_id)], "source": "script", "name": state.spec.name}


def update_scripted_actors(states: list[ScriptedActorState], ego: Any, frame: int, t_s: float) -> list[dict[str, Any]]:
    """
    One tick of the scenario: check triggers, command actors, return new trigger events.

    Args:
        states: spawned scripted actors.
        ego:    ego actor.
        frame:  tick index.
        t_s:    scenario time, seconds.
    """
    events = []
    ego_loc = ego.get_location()
    for state in states:
        if state.trigger_t_s is None and is_triggered(state.spec.trigger, t_s, ego_loc.distance(state.actor.get_location())):
            state.trigger_t_s = t_s
            events.append(trigger_event(state, ego.id, frame, t_s))
        step_actor(state, t_s)
    return events


def step_actor(state: ScriptedActorState, t_s: float) -> None:
    """Command one scripted actor for this tick (opens doors once when triggered)."""
    is_walker = state.actor.type_id.startswith("walker.")
    if state.trigger_t_s is None:
        apply_command(state.actor, command_before_trigger(state.spec), is_walker)
        return
    behaviour = state.spec.behaviour
    if behaviour.kind == "open_door" and not state.door_opened:
        open_door(state.actor, behaviour.door_side)
        state.door_opened = True
    apply_command(state.actor, behaviour_command(behaviour, t_s - state.trigger_t_s), is_walker)
