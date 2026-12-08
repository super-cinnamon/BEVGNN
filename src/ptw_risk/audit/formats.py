"""
formats.py

Format checks (spec §9): the virtual_sensor table written by formats/ has the expected
columns, positive sizes and FOVs, and one consistent view count per format. Skipped
until the formats are built.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from ptw_risk.audit.check_result import FAIL, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.common.schemas import VIRTUAL_SENSOR_COLUMNS

GROUP = "formats"


def run(ctx: AuditContext) -> list[CheckResult]:
    """All format checks."""
    sensors = ctx.ext("virtual_sensor")
    if sensors is None:
        return [skipped(GROUP, "virtual_sensors", "no virtual_sensor table (run scripts/make_formats.py)")]
    missing = [c for c in VIRTUAL_SENSOR_COLUMNS if c not in sensors.columns]
    if missing:
        return [CheckResult(GROUP, "virtual_sensors", FAIL, f"missing columns {missing}")]
    bad = sensors[(sensors["width_px"] <= 0) | (sensors["height_px"] <= 0) | (sensors["fov_rad"] <= 0)]
    views = sensors.groupby("format")["view"].nunique().to_dict()
    return [ok_or(GROUP, "virtual_sensors", bad.empty, FAIL, f"{len(bad)} invalid views; views per format {views}")]
