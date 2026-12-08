"""Tests for box_gap, future_mask, risk_levels, collisions and pair_future (hand-computed)."""
import numpy as np
import pandas as pd

from ptw_risk.labels.box_gap import footprint_corners_batch, footprint_gaps_m
from ptw_risk.labels.future_mask import future_complete, window_indices
from ptw_risk.labels.pair_future import compute_pair_labels, pairs_within_radius
from ptw_risk.labels.risk_levels import conflict_flag, risk_level
from ptw_risk.labels.scene_arrays import build_scene_arrays
from tests.labels.helpers import agent_rows, cfg, straight

T = np.round(np.arange(0, 6.01, 0.5), 3)  # 13 samples, 6 s


def test_footprint_gap_batch():
    corners_a = footprint_corners_batch(np.array([[0.0, 0.0]]), np.array([2.0]), np.array([4.0]), np.array([0.0]))
    corners_b = footprint_corners_batch(np.array([[5.0, 0.0]]), np.array([0.8]), np.array([2.0]), np.array([0.0]))
    # car front at x = 2, bike rear at x = 4 -> gap 2 m (same case as common test).
    assert np.allclose(footprint_gaps_m(corners_a, corners_b), [2.0])
    assert np.allclose(corners_a[0, 0], [2.0, 1.0])


def test_future_mask_and_window():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    assert list(future_complete(t, 2.0, 0.01)) == [True, True, False, False]
    assert list(window_indices(t, 1, 2.0, 0.01)) == [1, 2, 3]


def test_risk_rules():
    c = cfg()
    gap = np.array([0.0, 0.5, 0.5, 2.0, 3.0, 4.0])
    t_min = np.array([1.0, 2.0, 4.0, 4.0, 1.0, 1.0])
    coll = np.array([False, False, False, False, False, True])
    # 0 m -> 3; 0.5 m at 2 s -> 2; 0.5 m at 4 s -> 1 (level-2 time limit 3 s); 2 m -> 1; 3 m -> 0; collision -> 3.
    assert list(risk_level(gap, t_min, coll, c)) == [3, 2, 1, 1, 0, 3]
    assert list(conflict_flag(gap, coll, c.conflict_gap_m)) == [True, True, True, False, False, True]


def test_pairs_within_radius():
    xy = np.array([[0.0, 0.0], [30.0, 0.0], [60.0, 0.0]])
    s, r = pairs_within_radius(xy, np.array([True, True, True]), 50.0)
    assert set(zip(s, r)) == {(0, 1), (1, 0), (1, 2), (2, 1)}


def head_on_scene():
    """Ego at 10 m/s along +x; a 4 m car stopped at x = 40 (front-to-rear 2 m sizes).

    Ego: 2 m long, 0.8 m wide, front at x_e + 1. Car rear at 38. Gap(t) = 38 - (10 t + 1) = 37 - 10 t,
    clipped at 0 from t = 3.7 s. Other: a bike far away (100 m) never paired.
    """
    ego_xy, ego_v = straight(T, [0, 0], [10, 0])
    car_xy, car_v = straight(T, [40, 0], [0, 0])
    far_xy, far_v = straight(T, [0, 100], [0, 0])
    return pd.concat([
        agent_rows("ego", "motorcycle", T, ego_xy, ego_v, size_wl=(0.8, 2.0), is_ego=True),
        agent_rows("car", "car", T, car_xy, car_v),
        agent_rows("far", "bicycle", T, far_xy, far_v, size_wl=(0.6, 1.8)),
    ])


def test_pair_future_head_on():
    labels = compute_pair_labels(build_scene_arrays(head_on_scene()), cfg())
    # Samples with a complete 5 s future: t = 0, 0.5, 1.0 (scene ends at 6 s).
    assert sorted(labels.sample_token.unique()) == ["s0_0", "s0_1", "s0_2"]
    row = labels[(labels.sample_token == "s0_0") & (labels.sender_instance == "car")].iloc[0]
    # At t = 0 the car is 40 m away (within 50 m). Gap reaches 0 first at the 4.0 s sample (37 - 40 < 0).
    assert row.min_gap_m == 0.0 and np.isclose(row.t_min_s, 4.0)
    assert np.isclose(row.dspeed_mps, -10.0)  # sender car 0 m/s minus receiver ego 10 m/s
    assert row.collision and row.y_conflict and row.risk_level == 3
    assert len(labels[labels.sample_token == "s0_0"]) == 2  # car->ego and ego->car only


def test_pair_future_near_miss_and_sensor_collision():
    # Car passes the stopped ego laterally at 1.8 m centre offset: gap = 1.8 - 1.0 - 0.4 = 0.4 m.
    ego_xy, ego_v = straight(T, [0, 0], [0, 0])
    car_xy, car_v = straight(T, [-20, 1.8], [10, 0])
    rows = pd.concat([agent_rows("ego", "motorcycle", T, ego_xy, ego_v, size_wl=(0.8, 2.0), is_ego=True),
                      agent_rows("car", "car", T, car_xy, car_v)])
    labels = compute_pair_labels(build_scene_arrays(rows), cfg())
    first = labels[(labels.sample_token == "s0_0") & (labels.sender_instance == "car")].iloc[0]
    assert np.isclose(first.min_gap_m, 0.4) and not first.collision
    # Longitudinal overlap starts at t = 1.7 s (car front reaches x = -1); first sample is 2.0 s.
    assert np.isclose(first.t_min_s, 2.0)
    assert first.y_conflict and first.risk_level == 2  # 0.4 m <= 1.0 m within 3 s
    events = pd.DataFrame({"scene_token": ["s0"], "event_type": ["collision"], "t_us": [2_000_000],
                           "sample_token": ["s0_4"], "participants": ["ego;car"], "source": ["script"]})
    hit = compute_pair_labels(build_scene_arrays(rows), cfg(), events)
    assert hit[hit.sample_token == "s0_0"].collision.all()
