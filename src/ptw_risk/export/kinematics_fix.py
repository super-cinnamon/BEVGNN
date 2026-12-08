"""
kinematics_fix.py

Spec §6.2 audit fix: CARLA reports zero velocity for AI-controlled walkers, so for the
configured categories (pedestrians) velocity and acceleration are recomputed from
positions by central differences (labels/kinematics.py), per instance.

Inputs : agent_state DataFrame (common/schemas.AGENT_STATE_COLUMNS, global frame)
Outputs: the same DataFrame with vx/vy/vz and ax/ay/az replaced for those categories
Used by: ext_tables/agent_state.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)

US_PER_S = 1e6
POS_COLS = ["x_m", "y_m", "z_m"]
VEL_COLS = ["vx_mps", "vy_mps", "vz_mps"]
ACC_COLS = ["ax_mps2", "ay_mps2", "az_mps2"]


def derive_instance_kinematics(track: pd.DataFrame) -> pd.DataFrame:
    """
    Velocity and acceleration of one instance from its positions.

    Args:
        track: rows of one instance, sorted by t_us.

    Returns:
        Copy with VEL_COLS and ACC_COLS recomputed (m/s, m/s^2, global frame).
    """
    from ptw_risk.labels.kinematics import central_difference  # worker B (spec §7)

    out = track.copy()
    t_s = out["t_us"].to_numpy(dtype=float) / US_PER_S
    vel = central_difference(out[POS_COLS].to_numpy(dtype=float), t_s)  # [T, 3]
    out[VEL_COLS] = vel
    out[ACC_COLS] = central_difference(vel, t_s)  # [T, 3]
    return out


def fix_kinematics(agent_state: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """
    Replace velocity / acceleration of every instance whose category is in `categories`.

    Args:
        agent_state: AGENT_STATE_COLUMNS DataFrame.
        categories:  fine classes to fix (config: export.derive_kinematics_for).

    Returns:
        New DataFrame, same row order.
    """
    selected = agent_state["category"].isin(categories)
    if not selected.any():
        return agent_state
    fixed_parts = [derive_instance_kinematics(track.sort_values("t_us"))
                   for _, track in agent_state[selected].groupby("instance_token") if len(track) > 1]
    if not fixed_parts:
        return agent_state
    fixed = pd.concat(fixed_parts)
    out = agent_state.copy()
    out.loc[fixed.index, VEL_COLS + ACC_COLS] = fixed[VEL_COLS + ACC_COLS].to_numpy(dtype=float)
    log.debug("recomputed kinematics of %d rows (%s)", len(fixed), categories)
    return out
