"""
lean.py

Lean checks (spec §5.2): the kinematic lean in ext/ego_state stays physically plausible
and the IMU-estimated lean agrees with it (RMSE warning threshold).

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext

GROUP = "lean"


def run(ctx: AuditContext) -> list[CheckResult]:
    """All lean checks."""
    ego = ctx.ext("ego_state")
    if ego is None or ego.empty:
        return [skipped(GROUP, "lean", "no ego_state table")]
    lean = ego["lean_true_rad"].to_numpy()
    max_lean = float(np.abs(lean).max())
    rmse = float(np.sqrt(np.mean((ego["lean_imu_rad"].to_numpy() - lean) ** 2)))
    return [ok_or(GROUP, "lean_range", max_lean <= ctx.audit.max_lean_rad, FAIL, f"max |lean| {max_lean:.3f} rad"),
            ok_or(GROUP, "imu_lean_agreement", rmse <= ctx.audit.lean_imu_rmse_warn_rad, WARN,
                  f"RMSE(IMU lean - kinematic lean) {rmse:.3f} rad")]
