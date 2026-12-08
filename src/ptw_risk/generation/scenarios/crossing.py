"""
crossing.py

Shared geometry for scenarios where an actor crosses the ego's path at a right angle
(red-light runner, crossing near-miss). Pure helper, no CARLA.

Inputs : ego speed, conflict distance, crosser speed, arrival-time offset
Outputs: crosser start offset (ego frame) and heading
Used by: red_light_runner.py, near_miss.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.generation.scenarios.plan import side_sign


def crossing_start(ego_speed_mps: float, conflict_ahead_m: float, crosser_speed_mps: float,
                   time_offset_s: float, side: str) -> tuple[float, float, float]:
    """
    Where a crosser must start so it reaches the conflict point `time_offset_s` after the ego.

    The ego reaches the conflict point (conflict_ahead_m, 0) at t_e = conflict_ahead_m / v_ego.
    The crosser reaches it at t_e + time_offset_s, so it starts that far times its speed to
    the side and heads across.

    Args:
        ego_speed_mps:     ego speed, m/s (> 0).
        conflict_ahead_m:  conflict point ahead of the ego, metres.
        crosser_speed_mps: crosser speed, m/s.
        time_offset_s:     crosser arrival minus ego arrival, seconds (0 = collision course).
        side:              'left' or 'right': where the crosser comes from.

    Returns:
        (offset_x_m, offset_y_m, heading_rad) in the ego frame.

    Example:
        v_ego = 10, conflict 40 m, crosser 10 m/s, offset 0, from the right
        -> (40, -40, +pi/2).
    """
    sign = side_sign(side)
    arrival_s = conflict_ahead_m / ego_speed_mps + time_offset_s
    lateral_m = crosser_speed_mps * arrival_s
    return conflict_ahead_m, sign * lateral_m, -sign * np.pi / 2.0
