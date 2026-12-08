"""
inventory.py

Inventory checks: manifest, splits file, every nuScenes JSON table and the per-channel
sample folders exist; reports basic counts.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from ptw_risk.audit.check_result import BLOCKER, FAIL, CheckResult, first_items, ok_or
from ptw_risk.audit.context import AuditContext
from ptw_risk.export.file_layout import MANIFEST_FILE, SPLITS_FILE
from ptw_risk.export.nuscenes_tables.table_io import TABLE_NAMES

GROUP = "inventory"


def check_files(ctx: AuditContext) -> CheckResult:
    """manifest.json and splits.json exist."""
    missing = [f for f in (MANIFEST_FILE, SPLITS_FILE) if not (ctx.data_root / f).exists()]
    return ok_or(GROUP, "manifest_and_splits", not missing, BLOCKER, f"missing: {missing}" if missing else "present")


def check_tables(ctx: AuditContext) -> CheckResult:
    """Every nuScenes JSON table exists."""
    missing = [t for t in TABLE_NAMES if ctx.table(t) is None]
    counts = {t: len(ctx.table(t)) for t in TABLE_NAMES if ctx.table(t) is not None}
    return ok_or(GROUP, "json_tables", not missing, BLOCKER,
                 f"missing: {missing}" if missing else f"row counts: {counts}")


def check_sample_folders(ctx: AuditContext) -> CheckResult:
    """samples/CUBE_*, INST_*, EGO_* exist for every expected channel."""
    faces = [c.split("_", 1)[1] for c in ctx.audit.expected_channels]
    folders = [f"samples/{p}_{f}" for p in ("CUBE", "INST", "EGO") for f in faces]
    missing = [f for f in folders if not (ctx.data_root / f).is_dir()]
    return ok_or(GROUP, "sample_folders", not missing, FAIL, f"missing: {first_items(missing)}" if missing else "present")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All inventory checks."""
    return [check_files(ctx), check_tables(ctx), check_sample_folders(ctx)]
