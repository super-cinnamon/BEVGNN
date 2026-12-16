"""
splits.py

Split checks (spec §6.4): splits are disjoint and cover every scene, held-out towns and
weathers appear only in test, and the scene table's split field agrees with splits.json.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from ptw_risk.audit.check_result import BLOCKER, FAIL, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.common.io.json_io import read_json
from ptw_risk.export.file_layout import SPLITS_FILE

GROUP = "splits"


def split_of(splits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Scene name -> list of splits it appears in."""
    out: dict[str, list[str]] = {}
    for split, names in splits.items():
        for name in names:
            out.setdefault(name, []).append(split)
    return out


def check_partition(scenes: list[dict], membership: dict[str, list[str]]) -> CheckResult:
    """Every scene in exactly one split."""
    names = {s["name"] for s in scenes}
    bad = [n for n in names if len(membership.get(n, [])) != 1] + sorted(set(membership) - names)
    return ok_or(GROUP, "partition", not bad, BLOCKER, f"bad scenes: {first_items(bad)}" if bad else "disjoint, complete")


def check_held_out(ctx: AuditContext, scenes: list[dict], membership: dict[str, list[str]]) -> CheckResult:
    """Held-out towns / weathers only in test, and test only held-out scenes (rule-based splits only)."""
    cfg = ctx.splits
    if cfg.fixed_splits_file:
        return skipped(GROUP, "held_out", f"fixed splits from {cfg.fixed_splits_file}: no held-out rule")
    bad = [s["name"] for s in scenes
           if (s["town"] in cfg.held_out_towns or s["weather"] in cfg.held_out_weathers) != ("test" in membership.get(s["name"], []))]
    return ok_or(GROUP, "held_out", not bad, BLOCKER, f"leaking scenes: {first_items(bad)}" if bad else "no leakage")


def check_scene_field(scenes: list[dict], membership: dict[str, list[str]]) -> CheckResult:
    """scene.split matches splits.json."""
    bad = [s["name"] for s in scenes if [s.get("split")] != membership.get(s["name"])]
    return ok_or(GROUP, "scene_split_field", not bad, FAIL, f"mismatch: {first_items(bad)}" if bad else "consistent")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All split checks."""
    scenes, path = ctx.table("scene"), ctx.data_root / SPLITS_FILE
    if scenes is None or not path.exists():
        return [skipped(GROUP, "splits", "no scene table or splits.json")]
    membership = split_of(read_json(path))
    return [check_partition(scenes, membership), check_held_out(ctx, scenes, membership),
            check_scene_field(scenes, membership)]
