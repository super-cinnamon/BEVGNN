"""
labels.py

Label checks (spec §7): the pair_label and action extension tables (written after
scripts/derive_labels.py) have the expected columns, the conflict rate is plausible, and
action names are the configured ones. Skipped until labels are derived.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.common.dataset_config import load_action_names
from ptw_risk.common.schemas import ACTION_COLUMNS, PAIR_LABEL_COLUMNS

GROUP = "labels"


def check_pair_labels(ctx: AuditContext) -> list[CheckResult]:
    """Columns and conflict rate of pair_label."""
    pairs = ctx.ext("pair_label")
    if pairs is None:
        return [skipped(GROUP, "pair_labels", "no pair_label table (run scripts/derive_labels.py)")]
    missing = [c for c in PAIR_LABEL_COLUMNS if c not in pairs.columns]
    if missing:
        return [CheckResult(GROUP, "pair_label_columns", FAIL, f"missing columns {missing}")]
    complete = pairs[pairs["future_complete"]]
    rate = float(complete["y_conflict"].mean()) if len(complete) else 0.0
    low, high = ctx.audit.conflict_rate_range
    return [ok_or(GROUP, "pair_label_columns", True, FAIL, f"{len(pairs)} pairs"),
            ok_or(GROUP, "conflict_rate", low <= rate <= high, WARN, f"conflict rate {rate:.4f} (expected {low}-{high})")]


def check_actions(ctx: AuditContext) -> CheckResult:
    """Columns and action names of the action table."""
    actions = ctx.ext("action")
    if actions is None:
        return skipped(GROUP, "actions", "no action table (run scripts/derive_labels.py)")
    missing = [c for c in ACTION_COLUMNS if c not in actions.columns]
    unknown = sorted(set(actions["action"]) - set(load_action_names())) if not missing else []
    ok = not missing and not unknown
    return ok_or(GROUP, "actions", ok, FAIL,
                 f"missing columns {missing}, unknown actions {unknown}" if not ok else f"{len(actions)} action labels")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All label checks."""
    return check_pair_labels(ctx) + [check_actions(ctx)]
