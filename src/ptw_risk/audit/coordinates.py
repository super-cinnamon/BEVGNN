"""
coordinates.py

Coordinate checks: unit quaternions, level (yaw-only) ego poses (spec §4), finite and
positive box sizes, annotations within the configured range of the ego.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext

GROUP = "coordinates"


def quaternion_errors(rows: list[dict], tol: float) -> int:
    """Number of rows whose `rotation` quaternion norm differs from 1 by more than tol."""
    if not rows:
        return 0
    norms = np.linalg.norm(np.array([r["rotation"] for r in rows], dtype=float), axis=1)
    return int((np.abs(norms - 1.0) > tol).sum())


def check_quaternions(ctx: AuditContext) -> CheckResult:
    """Unit quaternions in ego_pose, calibrated_sensor and sample_annotation."""
    tol = ctx.audit.quaternion_norm_tol
    bad = {t: quaternion_errors(ctx.table(t) or [], tol) for t in ("ego_pose", "calibrated_sensor", "sample_annotation")}
    bad = {t: n for t, n in bad.items() if n}
    return ok_or(GROUP, "unit_quaternions", not bad, FAIL, f"non-unit: {bad}" if bad else "all unit")


def check_level_ego(ctx: AuditContext) -> CheckResult:
    """Ego poses are yaw-only: quaternion x and y components ~ 0 (level ego frame, spec §4)."""
    rows = ctx.table("ego_pose")
    if not rows:
        return skipped(GROUP, "level_ego_pose", "no ego poses")
    xy = np.abs(np.array([r["rotation"] for r in rows])[:, 1:3])
    # For a yaw-only rotation x = y = 0; sin(tol / 2) bounds them for a tilt of tol.
    bad = int((xy > np.sin(ctx.audit.level_tol_rad / 2)).any(axis=1).sum())
    return ok_or(GROUP, "level_ego_pose", bad == 0, FAIL, f"{bad} tilted ego poses" if bad else "level")


def check_box_sizes(ctx: AuditContext) -> CheckResult:
    """Annotation sizes and translations finite, sizes positive."""
    rows = ctx.table("sample_annotation")
    if not rows:
        return skipped(GROUP, "box_sizes", "no annotations")
    sizes = np.array([r["size"] for r in rows], dtype=float)
    trans = np.array([r["translation"] for r in rows], dtype=float)
    bad = int((~np.isfinite(sizes).all(1) | (sizes <= 0).any(1) | ~np.isfinite(trans).all(1)).sum())
    return ok_or(GROUP, "box_sizes", bad == 0, FAIL, f"{bad} invalid boxes" if bad else f"{len(rows)} boxes valid")


def check_annotation_range(ctx: AuditContext) -> CheckResult:
    """Annotations lie within annotation_max_range_m of the ego pose of their sample."""
    rows, samples = ctx.table("sample_annotation"), ctx.table("sample_data")
    if not rows or not samples:
        return skipped(GROUP, "annotation_range", "no annotations or sample_data")
    pose_of_sample = {s["sample_token"]: s["ego_pose_token"] for s in samples}
    poses = ctx.by_token("ego_pose")
    far = [r for r in rows if r["sample_token"] in pose_of_sample and np.hypot(
        *(np.array(r["translation"][:2]) - poses[pose_of_sample[r["sample_token"]]]["translation"][:2]))
        > ctx.export.annotation_max_range_m]
    return ok_or(GROUP, "annotation_range", not far, WARN, f"{len(far)} annotations beyond range" if far else "in range")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All coordinate checks."""
    return [check_quaternions(ctx), check_level_ego(ctx), check_box_sizes(ctx), check_annotation_range(ctx)]
