"""
ego.py

Ego checks (spec §19.4): ego instances exist and are flagged, the ego is absent from the
ground-truth tracks, ego masks cover some pixels (coverage per face), and ego masks are
pure (every ego-mask pixel carries the ego instance id; rider and vehicle both present).
Writes an evidence overlay of the face with the largest ego coverage.

Ego false-positive rate and near-ego recall are model metrics: evaluation/ego_metrics.py.

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ptw_risk.audit.check_result import BLOCKER, FAIL, WARN, CheckResult, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.sampling import channel_rows, evenly_spaced, scene_of_file
from ptw_risk.common.io.image_io import read_image, write_image
from ptw_risk.common.io.mask_io import read_instance_png, read_mask
from ptw_risk.common.io.mot_io import read_mot
from ptw_risk.export.file_layout import mot_file_rel

GROUP = "ego"
OVERLAY_COLOUR = np.array([255, 0, 255], dtype=float)
OVERLAY_ALPHA = 0.5


def check_ego_instances(ctx: AuditContext) -> CheckResult:
    """Two is_ego instances (ego.motorcycle, ego.rider) per scene."""
    scenes = ctx.table("scene") or []
    ego = [i for i in ctx.table("instance") or [] if i.get("is_ego")]
    names = sorted({i["category_name"] for i in ego})
    ok = len(ego) == 2 * len(scenes) and names == ["ego.motorcycle", "ego.rider"]
    return ok_or(GROUP, "ego_instances", ok, FAIL, f"{len(ego)} ego instances for {len(scenes)} scenes, categories {names}")


def check_ego_not_tracked(ctx: AuditContext) -> CheckResult:
    """Ground-truth MOT files never contain the ego actor id."""
    leaks = []
    for scene, ego_id in ctx.ego_actor_ids().items():
        path = ctx.data_root / mot_file_rel(scene)
        if path.exists() and ego_id in set(read_mot(path)["track_id"]):
            leaks.append(scene)
    return ok_or(GROUP, "ego_not_in_gt_tracks", not leaks, BLOCKER, f"ego tracked in {leaks}" if leaks else "ego excluded")


def ego_mask_rows(ctx: AuditContext) -> list[tuple[str, str, str]]:
    """Sampled (face, instance file, ego-mask file) triples."""
    rows = evenly_spaced(channel_rows(ctx.table("sample_data") or [], "INST_"), ctx.audit.max_images_checked)
    return [(r["channel"].split("_", 1)[1], r["filename"], r["filename"].replace("INST_", "EGO_")) for r in rows]


def mask_stats(ctx: AuditContext, triples: list[tuple[str, str, str]]) -> tuple[dict, int, int, int]:
    """Coverage per face, impure pixel count, rider and vehicle pixel counts."""
    coverage, impure, rider, vehicle = defaultdict(list), 0, 0, 0
    ego_ids, values = ctx.ego_actor_ids(), ctx.export.ego_mask_values
    for face, inst_file, ego_file in triples:
        if not (ctx.data_root / ego_file).exists():
            continue
        mask = read_mask(ctx.data_root / ego_file)
        _, ids = read_instance_png(ctx.data_root / inst_file)
        coverage[face].append(float((mask != values.none).mean()))
        impure += int(((mask != values.none) & (ids != ego_ids.get(scene_of_file(inst_file), -1))).sum())
        rider += int((mask == values.ego_rider).sum())
        vehicle += int((mask == values.ego_vehicle).sum())
    return {f: float(np.mean(v)) for f, v in coverage.items()}, impure, rider, vehicle


def write_overlay(ctx: AuditContext, triples: list[tuple[str, str, str]], face: str) -> list[str]:
    """Evidence image: first sampled RGB of `face` with the ego mask tinted."""
    face_files = [(i, e) for f, i, e in triples if f == face]
    rgb_path = ctx.data_root / face_files[0][0].replace("INST_", "CUBE_").replace(ctx.export.mask_ext, ctx.export.image_ext)
    if not rgb_path.exists():
        return []
    image = read_image(rgb_path).astype(float)
    mask = read_mask(ctx.data_root / face_files[0][1]) != ctx.export.ego_mask_values.none
    image[mask] = (1 - OVERLAY_ALPHA) * image[mask] + OVERLAY_ALPHA * OVERLAY_COLOUR
    out = ctx.evidence_path(f"ego_mask_overlay_{face}.png")
    write_image(image.astype(np.uint8), out)
    return [str(out)]


def check_masks(ctx: AuditContext) -> list[CheckResult]:
    """Ego mask coverage per face and purity."""
    triples = ego_mask_rows(ctx)
    coverage, impure, rider, vehicle = mask_stats(ctx, triples)
    if not coverage:
        return [skipped(GROUP, "ego_masks", "no ego masks")]
    best = max(coverage, key=coverage.get)
    text = {f: round(v, 4) for f, v in coverage.items()}
    return [ok_or(GROUP, "ego_mask_coverage", coverage[best] >= ctx.audit.min_ego_mask_coverage, WARN,
                  f"mean coverage per face {text}", write_overlay(ctx, triples, best)),
            ok_or(GROUP, "ego_mask_purity", impure == 0, FAIL, f"{impure} ego-mask pixels with another instance id"),
            ok_or(GROUP, "ego_rider_vs_vehicle", rider > 0 and vehicle > 0, WARN,
                  f"rider px {rider}, vehicle px {vehicle} (both expected; VERIFY rider tag, spec §22)")]


def run(ctx: AuditContext) -> list[CheckResult]:
    """All ego checks."""
    return [check_ego_instances(ctx), check_ego_not_tracked(ctx)] + check_masks(ctx)
