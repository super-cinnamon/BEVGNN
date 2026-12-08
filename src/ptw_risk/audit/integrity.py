"""
integrity.py

Integrity checks: every token reference resolves (foreign keys), every file named by
sample_data exists, and prev / next linked lists are consistent.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from ptw_risk.audit.check_result import BLOCKER, FAIL, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext

GROUP = "integrity"

# (table, field, referenced table)
FOREIGN_KEYS = [
    ("scene", "log_token", "log"),
    ("sample", "scene_token", "scene"),
    ("sample_data", "sample_token", "sample"),
    ("sample_data", "ego_pose_token", "ego_pose"),
    ("sample_data", "calibrated_sensor_token", "calibrated_sensor"),
    ("calibrated_sensor", "sensor_token", "sensor"),
    ("sample_annotation", "sample_token", "sample"),
    ("sample_annotation", "instance_token", "instance"),
    ("instance", "category_token", "category"),
]
LINKED_TABLES = ("sample", "sample_annotation", "sample_data")


def dangling(ctx: AuditContext, table: str, key: str, target: str) -> list[str]:
    """Values of `table.key` that are not tokens of `target`."""
    targets = ctx.by_token(target)
    return [row[key] for row in (ctx.table(table) or []) if row[key] not in targets]


def check_foreign_keys(ctx: AuditContext) -> CheckResult:
    """All references resolve."""
    problems = []
    for table, key, target in FOREIGN_KEYS:
        bad = dangling(ctx, table, key, target)
        if bad:
            problems.append(f"{table}.{key}: {len(bad)} dangling")
    return ok_or(GROUP, "foreign_keys", not problems, BLOCKER, "; ".join(problems) or "all references resolve")


def check_files_exist(ctx: AuditContext) -> CheckResult:
    """Every sample_data file exists."""
    rows = ctx.table("sample_data")
    if rows is None:
        return skipped(GROUP, "files_exist", "no sample_data table")
    missing = [r["filename"] for r in rows if not (ctx.data_root / r["filename"]).exists()]
    return ok_or(GROUP, "files_exist", not missing, FAIL,
                 f"{len(missing)} missing: {first_items(missing)}" if missing else f"{len(rows)} files present")


def broken_links(rows: list[dict]) -> int:
    """Number of rows whose `next` row does not point back with `prev`."""
    by_token = {r["token"]: r for r in rows}
    return sum(1 for r in rows if r["next"] and by_token.get(r["next"], {}).get("prev") != r["token"])


def check_links(ctx: AuditContext) -> CheckResult:
    """prev / next consistency of linked tables."""
    broken = {t: broken_links(ctx.table(t) or []) for t in LINKED_TABLES}
    bad = {t: n for t, n in broken.items() if n}
    return ok_or(GROUP, "prev_next_links", not bad, FAIL, f"broken links: {bad}" if bad else "consistent")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All integrity checks."""
    return [check_foreign_keys(ctx), check_files_exist(ctx), check_links(ctx)]
