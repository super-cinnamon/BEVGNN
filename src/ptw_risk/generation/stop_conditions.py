"""
stop_conditions.py

When a scene ends and which ticks are recorded (spec §5.2): a scene runs for its
scenario duration; after a collision it keeps running `post_crash_s` (>= 5 s) and then
stops; the first `drop_first_frames` ticks (frame 0) are never written.

Inputs : tick index, simulation time (s), crash time (s or None), config values
Outputs: booleans
Used by: generation/pass1_simulate.py
"""
from __future__ import annotations

from typing import Optional


def should_record(tick_index: int, drop_first_frames: int) -> bool:
    """True if the tick is written to the raw output (frame 0 is dropped)."""
    return tick_index >= drop_first_frames


def is_scene_done(t_s: float, duration_s: float, crash_t_s: Optional[float], post_crash_s: float) -> bool:
    """
    True when the scene should stop.

    Without a crash the scene stops at `duration_s`. With a crash at `crash_t_s` it stops at
    crash_t_s + post_crash_s, even if that is past `duration_s`, so the aftermath is
    always recorded.

    Args:
        t_s:          current simulation time since scene start, seconds.
        duration_s:   scenario duration, seconds.
        crash_t_s:    time of the first ego collision, or None.
        post_crash_s: recording time kept after a crash, seconds.
    """
    if crash_t_s is not None:
        return t_s >= crash_t_s + post_crash_s
    return t_s >= duration_s


def max_ticks(duration_s: float, post_crash_s: float, fixed_delta_s: float) -> int:
    """Upper bound on the number of ticks of a scene (safety stop for the main loop)."""
    return int(round((duration_s + post_crash_s) / fixed_delta_s)) + 1
