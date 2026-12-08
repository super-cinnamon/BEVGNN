"""
check_result.py

The result of one audit check and small constructors for each status.

Statuses: pass, warn, fail, blocker (dataset unusable until fixed), skip (inputs absent).

Inputs : check name, message, evidence paths
Outputs: CheckResult
Used by: every check group, runner.py, report.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

PASS, WARN, FAIL, BLOCKER, SKIP = "pass", "warn", "fail", "blocker", "skip"
STATUSES = (PASS, WARN, FAIL, BLOCKER, SKIP)


@dataclass
class CheckResult:
    """One audit check: group, name, status, human-readable message, evidence files."""

    group: str
    name: str
    status: str
    message: str
    evidence: list[str] = field(default_factory=list)


def ok_or(group: str, name: str, ok: bool, bad_status: str, message: str, evidence: list[str] | None = None) -> CheckResult:
    """PASS when `ok`, else `bad_status`, with the same message."""
    return CheckResult(group, name, PASS if ok else bad_status, message, evidence or [])


def skipped(group: str, name: str, reason: str) -> CheckResult:
    """A check whose inputs are absent."""
    return CheckResult(group, name, SKIP, reason)


def first_items(items: list, count: int = 5) -> str:
    """Short text listing the first `count` items, for messages."""
    shown = ", ".join(str(i) for i in items[:count])
    return shown + (f" ... (+{len(items) - count})" if len(items) > count else "")
