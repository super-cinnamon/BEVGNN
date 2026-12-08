"""
cube.py

Cube checks: every sample has every expected channel, and each calibrated channel points
where its name says (spec §6.2 fix: a LEFT channel must look left). The optical axis
(optical z) of each calibration is compared with export.yaml channel_directions.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ptw_risk.audit.check_result import BLOCKER, FAIL, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.common.geometry.equirect import lonlat_to_direction
from ptw_risk.common.geometry.rotations import quaternion_to_matrix

GROUP = "cube"


def check_channels_per_sample(ctx: AuditContext) -> CheckResult:
    """Each sample has a sample_data row for every expected RGB channel."""
    rows, samples = ctx.table("sample_data"), ctx.table("sample")
    if rows is None or samples is None:
        return skipped(GROUP, "channels_per_sample", "no sample_data / sample table")
    expected = set(ctx.audit.expected_channels)
    have = Counter(r["sample_token"] for r in rows if r.get("channel") in expected)
    incomplete = [s["token"] for s in samples if have.get(s["token"], 0) != len(expected)]
    return ok_or(GROUP, "channels_per_sample", not incomplete, FAIL,
                 f"{len(incomplete)} incomplete samples" if incomplete else f"{len(samples)} samples complete")


def axis_error_deg(rotation_wxyz: list[float], yaw_deg: float, pitch_deg: float) -> float:
    """Angle (deg) between a calibration's optical axis and the expected direction."""
    axis = quaternion_to_matrix(np.array(rotation_wxyz))[:, 2]  # optical z in the ego frame
    expected = lonlat_to_direction(np.deg2rad([yaw_deg]), np.deg2rad([pitch_deg]))[0]
    return float(np.degrees(np.arccos(np.clip(axis @ expected, -1.0, 1.0))))


def check_channel_directions(ctx: AuditContext) -> CheckResult:
    """Every RGB channel calibration points in its named direction."""
    sensors = ctx.by_token("sensor")
    calibs = ctx.table("calibrated_sensor")
    if not calibs:
        return skipped(GROUP, "channel_directions", "no calibrations")
    wrong = []
    for calib in calibs:
        channel = sensors.get(calib["sensor_token"], {}).get("channel", "")
        if channel in ctx.export.channel_directions:
            error = axis_error_deg(calib["rotation"], *ctx.export.channel_directions[channel])
            if error > ctx.audit.channel_direction_tol_deg:
                wrong.append(f"{channel} off by {error:.0f} deg")
    return ok_or(GROUP, "channel_directions", not wrong, BLOCKER, first_items(wrong) if wrong else "all channels point as named")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All cube checks."""
    return [check_channels_per_sample(ctx), check_channel_directions(ctx)]
