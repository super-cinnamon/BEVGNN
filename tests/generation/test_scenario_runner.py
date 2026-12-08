"""Tests for the pure parts of scenario_runner.py."""
import numpy as np

from ptw_risk.generation.scenario_runner import (KinematicCommand, behaviour_command, command_to_carla_velocity,
                                                 is_triggered)
from ptw_risk.generation.scenarios.plan import Behaviour, Trigger


def test_triggers():
    assert is_triggered(Trigger("immediate"), 0.0, 100.0)
    assert not is_triggered(Trigger("time", 2.0), 1.9, 0.0) and is_triggered(Trigger("time", 2.0), 2.0, 0.0)
    assert is_triggered(Trigger("ego_distance", 10.0), 0.0, 9.0)
    assert not is_triggered(Trigger("ego_distance", 10.0), 0.0, 11.0)


def test_lateral_behaviour():
    behaviour = Behaviour("lateral", speed_mps=10.0, lateral_m=3.5, duration_s=2.0)
    assert behaviour_command(behaviour, 1.0) == KinematicCommand(10.0, 1.75, 0.0)
    assert behaviour_command(behaviour, 2.5) == KinematicCommand(10.0, 0.0, 0.0)


def test_turn_and_stop():
    turn = Behaviour("turn", speed_mps=5.0, yaw_rate_rps=-0.3, duration_s=3.0)
    assert behaviour_command(turn, 1.0).yaw_rate_rps == -0.3
    assert behaviour_command(Behaviour("stop"), 0.0) == KinematicCommand(0.0, 0.0, 0.0)


def test_command_to_carla():
    # Facing CARLA +x, moving left at 1 m/s -> CARLA vy = -1; left yaw rate -> negative CARLA yaw rate.
    velocity, yaw_rate_dps = command_to_carla_velocity(KinematicCommand(2.0, 1.0, 0.1), 0.0)
    assert np.allclose(velocity, [2.0, -1.0, 0.0]) and np.isclose(yaw_rate_dps, -np.rad2deg(0.1))
    # Facing CARLA +y (yaw 90): forward motion is CARLA +y.
    velocity, _ = command_to_carla_velocity(KinematicCommand(3.0, 0.0, 0.0), 90.0)
    assert np.allclose(velocity, [0.0, 3.0, 0.0])
