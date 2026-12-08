"""Tests for scenario planners and parameter sampling."""

import numpy as np
import pytest

from ptw_risk.common.config import CONFIG_ROOT
from ptw_risk.common.seeding import make_rng
from ptw_risk.generation.config_schema import ParamSpec, load_scenario_config
from ptw_risk.generation.params import sample_param, sample_scenario_params, time_of_day_of_preset
from ptw_risk.generation.scenarios import PLANNERS, plan_for
from ptw_risk.generation.scenarios.crossing import crossing_start

SCENARIO_TYPES = sorted(p.stem for p in (CONFIG_ROOT / "carla" / "scenarios").glob("*.yaml"))


def test_every_yaml_has_a_planner():
    assert set(SCENARIO_TYPES) == set(PLANNERS)


@pytest.mark.parametrize("scenario_type", SCENARIO_TYPES)
def test_planner_runs_for_many_seeds(scenario_type):
    cfg = load_scenario_config(scenario_type)
    for seed in range(20):
        plan = plan_for(scenario_type, sample_scenario_params(cfg, make_rng(seed)))
        assert plan.scenario_type == scenario_type and plan.ego_speed_mps > 0 and plan.actors


def test_sampling_is_seeded_and_in_range():
    spec = ParamSpec(min=2.0, max=3.0)
    values = [sample_param(spec, make_rng(5)) for _ in range(2)]
    assert values[0] == values[1] and 2.0 <= values[0] <= 3.0
    assert sample_param(ParamSpec(choices=["a"]), make_rng(0)) == "a"
    with pytest.raises(ValueError):
        sample_param(ParamSpec(), make_rng(0))


def test_crossing_start_hand_computed():
    x, y, heading = crossing_start(10.0, 40.0, 10.0, 0.0, "right")
    assert (x, y) == (40.0, -40.0) and np.isclose(heading, np.pi / 2)
    # Arrive 0.5 s before the ego: 3.5 s * 8 m/s = 28 m to the left, heading right.
    x, y, heading = crossing_start(10.0, 40.0, 8.0, -0.5, "left")
    assert np.isclose(y, 28.0) and np.isclose(heading, -np.pi / 2)


def test_cut_in_moves_towards_ego_lane():
    params = {"ego_speed_mps": 10.0, "gap_ahead_m": 8.0, "lane_width_m": 3.5, "side": "left",
              "trigger_time_s": 3.0, "manoeuvre_s": 2.0, "speed_delta_mps": -1.0}
    (cutter,) = plan_for("cut_in", params).actors
    assert cutter.offset_y_m == 3.5 and cutter.behaviour.lateral_m == -3.5 and cutter.speed_mps == 9.0


def test_hard_negative_agents_are_close():
    params = {"ego_speed_mps": 8.0, "n_agents": 3, "lateral_m": 2.0, "along_m": 1.0, "spacing_m": 7.0,
              "agent_kind": "vehicle"}
    actors = plan_for("hard_negative", params).actors
    assert [a.offset_y_m for a in actors] == [2.0, -2.0, 2.0]
    assert [a.offset_x_m for a in actors] == [1.0, 8.0, -6.0]


def test_time_of_day():
    keywords = {"Noon": "day", "Night": "night"}
    assert time_of_day_of_preset("WetCloudyNight", keywords, "day") == "night"
    assert time_of_day_of_preset("Foggy", keywords, "day") == "day"
