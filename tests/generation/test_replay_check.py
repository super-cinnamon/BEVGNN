"""Tests for replay_check.py."""
import numpy as np

from ptw_risk.generation.config_schema import load_generation_config
from ptw_risk.generation.replay_check import build_report, crash_dt_s, match_replay_ids, max_position_deviation


def test_max_deviation_and_missing():
    recorded = {1: {10: np.array([0.0, 0.0, 0.0]), 11: np.array([5.0, 0.0, 0.0])}, 2: {10: np.array([1.0, 0, 0])}}
    replayed = {1: {10: np.array([0.0, 0.03, 0.0])}, 2: {10: np.array([1.0, 0.0, 0.04])}}
    max_dev, frame, actor, missing = max_position_deviation(recorded, replayed)
    assert np.isclose(max_dev, 0.04) and (frame, actor, missing) == (2, 10, 1)


def test_crash_dt():
    assert crash_dt_s(None, None, 0.1) is None
    assert crash_dt_s(10, None, 0.1) == float("inf")
    assert np.isclose(crash_dt_s(10, 12, 0.1), 0.2)


def test_match_replay_ids_by_type_and_position():
    recorded = [{"id": 1, "type_id": "a", "loc": [0, 0, 0]}, {"id": 2, "type_id": "a", "loc": [10, 0, 0]},
                {"id": 3, "type_id": "b", "loc": [0, 0, 0]}]
    replayed = [{"id": 101, "type_id": "a", "loc": [10.2, 0, 0]}, {"id": 102, "type_id": "a", "loc": [0.1, 0, 0]},
                {"id": 103, "type_id": "b", "loc": [50, 0, 0]}]
    assert match_replay_ids(recorded, replayed, 5.0) == {101: 2, 102: 1}


def test_report_thresholds():
    world = load_generation_config().world
    rec = {1: {1: np.zeros(3)}}
    assert build_report(rec, {1: {1: np.zeros(3)}}, (None, None), world).passed
    assert not build_report(rec, {1: {1: np.ones(3)}}, (None, None), world).passed
    assert not build_report(rec, {1: {1: np.zeros(3)}}, (5, None), world).passed
