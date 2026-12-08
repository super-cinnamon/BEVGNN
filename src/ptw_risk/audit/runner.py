"""
runner.py

Runs every audit check group on a dataset and writes the report (table.md,
results.json, evidence/). A crash inside one group is reported as a blocker of that
group so that the remaining groups still run.

Inputs : AuditContext, output folder
Outputs: list[CheckResult]; report files
Used by: scripts/audit.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.audit import (classes, coordinates, cube, ego, formats, identity, integrity, inventory, labels, lean,
                            map as map_checks, motion, splits)
from ptw_risk.audit.check_result import BLOCKER, CheckResult
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.report import write_report
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)

GROUPS = [("inventory", inventory), ("integrity", integrity), ("coordinates", coordinates), ("cube", cube),
          ("identity", identity), ("classes", classes), ("motion", motion), ("map", map_checks),
          ("labels", labels), ("lean", lean), ("formats", formats), ("splits", splits), ("ego", ego)]


def run_group(name: str, module, ctx: AuditContext) -> list[CheckResult]:
    """Run one group; an exception becomes a blocker result."""
    try:
        return module.run(ctx)
    except Exception as err:  # noqa: BLE001 - the audit must report, not stop
        log.exception("audit group %s crashed", name)
        return [CheckResult(name, "group_crashed", BLOCKER, f"{type(err).__name__}: {err}")]


def run_audit(ctx: AuditContext, out_dir: Path) -> list[CheckResult]:
    """
    Run all check groups and write the report.

    Args:
        ctx:     audit context.
        out_dir: report folder (table.md, results.json, evidence/).

    Returns:
        All check results, in group order.
    """
    results = [r for name, module in GROUPS for r in run_group(name, module, ctx)]
    write_report(results, Path(out_dir))
    return results
