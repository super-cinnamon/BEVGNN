"""
report.py

Writes the audit report: a Markdown table (table.md) and a JSON list (results.json),
with a summary count per status.

Inputs : list[CheckResult], output folder
Outputs: <out_dir>/table.md, <out_dir>/results.json
Used by: runner.py
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ptw_risk.audit.check_result import STATUSES, CheckResult
from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def summary(results: list[CheckResult]) -> dict[str, int]:
    """Count of results per status."""
    counts = Counter(r.status for r in results)
    return {s: counts.get(s, 0) for s in STATUSES}


def markdown_table(results: list[CheckResult]) -> str:
    """Markdown report with a summary line and one row per check."""
    lines = ["# Dataset audit", "", "Summary: " + ", ".join(f"{k} {v}" for k, v in summary(results).items()), "",
             "| group | check | status | message | evidence |", "|---|---|---|---|---|"]
    for r in results:
        message = r.message.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r.group} | {r.name} | {r.status} | {message} | {', '.join(r.evidence)} |")
    return "\n".join(lines) + "\n"


def write_report(results: list[CheckResult], out_dir: Path) -> None:
    """Write table.md and results.json into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table.md").write_text(markdown_table(results), encoding="utf-8")
    write_json({"summary": summary(results), "results": [asdict(r) for r in results]}, out_dir / "results.json")
    log.info("audit summary: %s (report in %s)", summary(results), out_dir)
