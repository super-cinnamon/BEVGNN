"""Tests for actions.py and derive.py with hand-built scenes."""
import numpy as np
import pandas as pd

from ptw_risk.labels.actions import compute_actions
from ptw_risk.labels.derive import derive_labels
from ptw_risk.labels.lane_arrays import build_lane_arrays
from ptw_risk.labels.scene_arrays import build_scene_arrays
from tests.labels.helpers import agent_rows, cfg, straight

T = np.round(np.arange(0, 3.01, 0.5), 3)  # 7 samples


def action_of(actions, instance, sample):
    return actions[(actions.instance_token == instance) & (actions.sample_token == sample)].action.iloc[0]


def test_parked_stopped_moving_turning():
    parked_xy, parked_v = straight(T, [10, 5], [0, 0])
    # Car stopped for the first samples then moving: never "parked".
    stop_go_v = np.where(T[:, None] < 1.0, 0.0, 5.0) * np.array([1.0, 0.0])
    stop_go = agent_rows("stopgo", "car", T, np.cumsum(stop_go_v * 0.5, axis=0), stop_go_v)
    turner_xy, turner_v = straight(T, [0, -10], [8, 0])
    turner = agent_rows("turn", "car", T, turner_xy, turner_v)
    turner["yaw_rate_rps"] = 0.3
    ped_xy, ped_v = straight(T, [5, 5], [0, 0])  # stopped pedestrian is "stopped", never "parked"
    rows = pd.concat([agent_rows("parked", "car", T, parked_xy, parked_v), stop_go, turner,
                      agent_rows("ped", "pedestrian", T, ped_xy, ped_v, size_wl=(0.5, 0.5))])
    scene = build_scene_arrays(rows)
    acts = compute_actions(scene, build_lane_arrays(scene, None), cfg())
    assert action_of(acts, "parked", "s0_3") == "parked"
    assert action_of(acts, "stopgo", "s0_0") == "stopped" and action_of(acts, "stopgo", "s0_4") == "moving"
    assert action_of(acts, "turn", "s0_2") == "turning"
    assert action_of(acts, "ped", "s0_2") == "stopped"
    assert (acts.action_id == [cfg().actions.index(a) for a in acts.action]).all()


def test_filtering_and_overtaking():
    # Moto at 8 m/s passes a car crawling at 2 m/s, 1.5 m to its right: alongside at t = 1.5 s
    # (moto x = 12, car x = 3 + 2*1.5 = 6 ... choose positions so that |dx| < 3 m at t = 1.0 s).
    moto_xy, moto_v = straight(T, [0, 0], [8, 0])
    car_xy, car_v = straight(T, [6, -1.5], [2, 0])   # at t = 1: moto x 8, car x 8 -> alongside
    bus_xy, bus_v = straight(T, [6, -4.0], [2, 0])   # 4 m lateral: overtaken (not filtered) by the moto
    car2_xy, car2_v = straight(T, [-20, 3.5], [5, 0])  # far behind everyone: never alongside
    rows = pd.concat([agent_rows("moto", "motorcycle", T, moto_xy, moto_v, size_wl=(0.8, 2.0)),
                      agent_rows("car", "car", T, car_xy, car_v), agent_rows("bus", "bus", T, bus_xy, bus_v),
                      agent_rows("car2", "car", T, car2_xy, car2_v)])
    scene = build_scene_arrays(rows)
    acts = compute_actions(scene, build_lane_arrays(scene, None), cfg())
    assert action_of(acts, "moto", "s0_2") == "filtering"   # t = 1.0 s
    assert action_of(acts, "moto", "s0_0") == "moving"      # t = 0: 6 m behind -> not alongside
    assert action_of(acts, "car", "s0_2") == "moving"


def test_lane_change_and_crossing():
    car_xy, car_v = straight(T, [0, 0], [10, 0])
    ped_xy, ped_v = straight(T, [20, 5], [0, -1])
    rows = pd.concat([agent_rows("car", "car", T, car_xy, car_v),
                      agent_rows("ped", "pedestrian", T, ped_xy, ped_v, size_wl=(0.5, 0.5))])
    samples = [f"s0_{i}" for i in range(len(T))]
    lane = pd.DataFrame({
        "sample_token": samples * 2, "instance_token": ["car"] * len(T) + ["ped"] * len(T),
        "road_id": [7] * len(T) * 2,
        "lane_id": [-1, -1, -1, -1, -2, -2, -2] + [0] * len(T),
        "lane_type": ["Driving"] * len(T) + ["Sidewalk", "Sidewalk", "Driving", "Driving", "Driving", "Driving", "Sidewalk"],
        "is_junction": [False] * len(T) * 2,
    })
    actions, pairs = derive_labels(rows, lane, cfg())
    # Window 1 s = 2 samples: sample 3 compares lane at 1 (-1) and 5 (-2) -> lane change.
    assert action_of(actions, "car", "s0_3") == "lane_change"
    assert action_of(actions, "car", "s0_0") == "moving"     # compares samples 0 and 2: both -1
    assert action_of(actions, "ped", "s0_2") == "crossing"
    assert action_of(actions, "ped", "s0_0") == "moving"
    assert pairs.empty  # scene is 3 s long < 5 s horizon: no complete future
