"""
classes.py

Class checks: every annotation category is a configured fine class, and the class
distribution includes motorcycles (needed for the separate motorcycle AP, spec §17).

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from collections import Counter

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext

GROUP = "classes"


def category_counts(ctx: AuditContext) -> Counter:
    """Annotation count per category name."""
    instances = ctx.by_token("instance")
    return Counter(instances.get(r["instance_token"], {}).get("category_name", "?")
                   for r in ctx.table("sample_annotation") or [])


def check_known_classes(ctx: AuditContext) -> CheckResult:
    """All annotated categories are fine classes."""
    counts = category_counts(ctx)
    if not counts:
        return skipped(GROUP, "known_classes", "no annotations")
    unknown = sorted(set(counts) - set(ctx.categories.names()))
    return ok_or(GROUP, "known_classes", not unknown, FAIL, f"unknown: {unknown}" if unknown else f"counts: {dict(counts)}")


def check_motorcycles_present(ctx: AuditContext) -> CheckResult:
    """At least one motorcycle / scooter annotation."""
    counts = category_counts(ctx)
    n_moto = sum(counts.get(c, 0) for c in ctx.categories.motorcycle_classes)
    return ok_or(GROUP, "motorcycles_present", n_moto > 0, WARN, f"{n_moto} motorcycle annotations")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All class checks."""
    return [check_known_classes(ctx), check_motorcycles_present(ctx)]
