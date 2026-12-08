"""
identity.py

Identity checks: the ego is never annotated, agent actor ids are unique per scene, and
no vehicle pixels belong to actors we do not know (spec §22: map-placed parked vehicles
must be disabled, otherwise they appear in images without annotations).

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ptw_risk.audit.check_result import BLOCKER, FAIL, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.sampling import channel_rows, evenly_spaced, scene_of_file
from ptw_risk.common.io.mask_io import read_instance_png

GROUP = "identity"


def check_ego_not_annotated(ctx: AuditContext) -> CheckResult:
    """No annotation references an is_ego instance."""
    instances = ctx.by_token("instance")
    rows = ctx.table("sample_annotation") or []
    ego_anns = [r["token"] for r in rows if instances.get(r["instance_token"], {}).get("is_ego")]
    return ok_or(GROUP, "ego_not_annotated", not ego_anns, BLOCKER,
                 f"{len(ego_anns)} ego annotations" if ego_anns else "ego never annotated")


def check_unique_actor_ids(ctx: AuditContext) -> CheckResult:
    """Within each scene, each actor id maps to a single agent instance."""
    agents = ctx.ext("agent_state")
    if agents is None:
        return skipped(GROUP, "unique_actor_ids", "no agent_state table")
    per_scene = agents.drop_duplicates(["scene_token", "instance_token"]).groupby("scene_token")["actor_id"]
    dupes = [t for t, ids in per_scene if ids.duplicated().any()]
    return ok_or(GROUP, "unique_actor_ids", not dupes, FAIL, f"duplicates in {len(dupes)} scenes" if dupes else "unique")


def unknown_vehicle_px(path, known_ids: set[int], vehicle_tags: list[int]) -> int:
    """Vehicle-tagged pixels of an instance image whose id is not a known actor."""
    tags, ids = read_instance_png(path)
    vehicle = np.isin(tags, vehicle_tags)
    return int((vehicle & ~np.isin(ids, list(known_ids))).sum())


def check_unannotated_vehicles(ctx: AuditContext) -> CheckResult:
    """Sampled instance images contain (almost) no pixels of unknown vehicles."""
    rows = evenly_spaced(channel_rows(ctx.table("sample_data") or [], "INST_"), ctx.audit.max_images_checked)
    known = ctx.agent_actor_ids()
    if not rows or not known:
        return skipped(GROUP, "unannotated_vehicles", "no instance images or agent_state")
    counts = Counter()
    for row in rows:
        scene = scene_of_file(row["filename"])
        counts[row["filename"]] = unknown_vehicle_px(ctx.data_root / row["filename"], known.get(scene, set()),
                                                     ctx.export.semantic_tags.vehicles)
    bad = [f"{f}: {n}px" for f, n in counts.items() if n > ctx.audit.unannotated_vehicle_px_max]
    return ok_or(GROUP, "unannotated_vehicles", not bad, FAIL,
                 f"{len(bad)}/{len(rows)} images: {first_items(bad, 3)}" if bad else f"{len(rows)} images clean")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All identity checks."""
    return [check_ego_not_annotated(ctx), check_unique_actor_ids(ctx), check_unannotated_vehicles(ctx)]
