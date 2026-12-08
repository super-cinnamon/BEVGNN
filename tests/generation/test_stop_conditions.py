"""Tests for stop_conditions.py."""
from ptw_risk.generation.stop_conditions import is_scene_done, max_ticks, should_record


def test_frame_zero_dropped():
    assert not should_record(0, 1) and should_record(1, 1)


def test_scene_end_without_and_with_crash():
    assert not is_scene_done(19.9, 20.0, None, 5.0) and is_scene_done(20.0, 20.0, None, 5.0)
    # Crash at 18 s: keep recording until 23 s, past the 20 s duration.
    assert not is_scene_done(22.9, 20.0, 18.0, 5.0) and is_scene_done(23.0, 20.0, 18.0, 5.0)
    # Early crash ends the scene early.
    assert is_scene_done(8.0, 20.0, 3.0, 5.0)


def test_max_ticks():
    assert max_ticks(20.0, 5.0, 0.1) == 251
