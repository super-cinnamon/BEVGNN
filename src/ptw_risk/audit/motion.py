"""
motion.py

Motion checks on ext/agent_state: plausible speeds per class, velocities consistent with
the finite differences of positions, and no moving pedestrians with zero velocity (the
CARLA AI-walker bug fixed in export, spec §6.2).

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext

GROUP = "motion"
US_PER_S = 1e6
PEDESTRIAN = "pedestrian"
DEFAULT_KEY = "default"


def speeds(agents: pd.DataFrame) -> np.ndarray:
    """Horizontal speed [N] of every row, m/s."""
    return np.hypot(agents["vx_mps"].to_numpy(), agents["vy_mps"].to_numpy())


def finite_difference_speed(agents: pd.DataFrame) -> pd.Series:
    """Speed from consecutive positions of the same instance (NaN for the first row)."""
    ordered = agents.sort_values(["instance_token", "t_us"])
    grouped = ordered.groupby("instance_token")
    dt_s = grouped["t_us"].diff() / US_PER_S
    dist = np.hypot(grouped["x_m"].diff(), grouped["y_m"].diff())
    return (dist / dt_s).reindex(agents.index)


def check_max_speed(ctx: AuditContext, agents: pd.DataFrame) -> CheckResult:
    """No agent exceeds the class speed limit of audit.yaml."""
    limits = agents["category"].map(lambda c: ctx.audit.max_speed_mps.get(c, ctx.audit.max_speed_mps[DEFAULT_KEY]))
    bad = agents[speeds(agents) > limits.to_numpy()]
    return ok_or(GROUP, "max_speed", bad.empty, WARN,
                 f"{len(bad)} rows too fast: {first_items(sorted(set(bad['category'])))}" if len(bad) else "plausible")


def check_velocity_consistency(ctx: AuditContext, agents: pd.DataFrame) -> CheckResult:
    """Median |reported speed - position-derived speed| per class within tolerance."""
    diff = (pd.Series(speeds(agents), index=agents.index) - finite_difference_speed(agents)).abs()
    per_class = diff.groupby(agents["category"]).median().dropna()
    bad = per_class[per_class > ctx.audit.velocity_consistency_mps]
    return ok_or(GROUP, "velocity_consistency", bad.empty, FAIL,
                 f"inconsistent: {bad.round(2).to_dict()}" if len(bad) else f"median errors {per_class.round(3).to_dict()}")


def check_pedestrian_velocity(ctx: AuditContext, agents: pd.DataFrame) -> CheckResult:
    """Moving pedestrians (by position) must not report zero velocity."""
    peds = agents[agents["category"] == PEDESTRIAN]
    moving = finite_difference_speed(agents).loc[peds.index] > ctx.export.motion.moving_speed_mps
    if not moving.any():
        return skipped(GROUP, "pedestrian_velocity", "no moving pedestrians")
    zero = speeds(peds[moving]) < ctx.export.motion.moving_speed_mps
    frac = float(zero.mean())
    return ok_or(GROUP, "pedestrian_velocity", frac <= ctx.audit.pedestrian_zero_velocity_frac_max, FAIL,
                 f"{frac:.0%} of moving pedestrians report ~zero velocity")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All motion checks."""
    agents = ctx.ext("agent_state")
    if agents is None or agents.empty:
        return [skipped(GROUP, "agent_state", "no agent_state table")]
    agents = agents[~agents["is_ego"]].reset_index(drop=True)
    return [check_max_speed(ctx, agents), check_velocity_consistency(ctx, agents), check_pedestrian_velocity(ctx, agents)]
