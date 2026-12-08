"""
map.py

BEV map checks (spec §6.4): a class raster and a validity raster exist for every sample,
with the configured grid shape and valid class indices; reports which classes have no
source data (e.g. no crosswalks in Town01 / Town02).

Inputs : AuditContext
Outputs: list[CheckResult]
Used by: runner.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.audit.check_result import FAIL, WARN, CheckResult, first_items, ok_or, skipped
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.sampling import evenly_spaced
from ptw_risk.common.geometry.bev_grid import grid_from_ranges
from ptw_risk.common.io.mask_io import read_mask
from ptw_risk.export.bev_maps.validity import decode_validity
from ptw_risk.export.file_layout import bev_file_rel, bev_valid_file_rel

GROUP = "map"


def check_rasters_exist(ctx: AuditContext) -> CheckResult:
    """Both rasters exist for every sample."""
    samples = ctx.table("sample")
    if not samples:
        return skipped(GROUP, "rasters_exist", "no samples")
    missing = [s["token"] for s in samples if not (ctx.data_root / bev_file_rel(s["token"])).exists()
               or not (ctx.data_root / bev_valid_file_rel(s["token"])).exists()]
    return ok_or(GROUP, "rasters_exist", not missing, FAIL,
                 f"{len(missing)} samples without rasters" if missing else f"{len(samples)} samples")


def check_raster_content(ctx: AuditContext) -> CheckResult:
    """Sampled rasters have the grid shape and values < number of classes."""
    samples = evenly_spaced(ctx.table("sample") or [], ctx.audit.max_images_checked)
    paths = [ctx.data_root / bev_file_rel(s["token"]) for s in samples]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return skipped(GROUP, "raster_content", "no rasters")
    bev = ctx.bev_map
    shape = grid_from_ranges(bev.x_range_m, bev.y_range_m, bev.resolution_m).shape
    bad = [p.name for p in paths if (r := read_mask(p)).shape != shape or r.max() >= len(bev.classes)]
    return ok_or(GROUP, "raster_content", not bad, FAIL, f"bad: {first_items(bad)}" if bad else f"{len(paths)} rasters ok")


def check_validity(ctx: AuditContext) -> CheckResult:
    """Warn about classes that are invalid (no source data) in sampled samples."""
    samples = evenly_spaced(ctx.table("sample") or [], ctx.audit.max_images_checked)
    paths = [p for s in samples if (p := ctx.data_root / bev_valid_file_rel(s["token"])).exists()]
    if not paths:
        return skipped(GROUP, "class_validity", "no validity rasters")
    classes = ctx.bev_map.classes
    valid = np.stack([decode_validity(read_mask(p), len(classes))[:, 0, 0] for p in paths])  # [S, C]
    invalid = [c for c, ok in zip(classes, valid.all(axis=0)) if not ok]
    return ok_or(GROUP, "class_validity", not invalid, WARN,
                 f"classes without data in some samples: {invalid}" if invalid else "all classes valid")


def run(ctx: AuditContext) -> list[CheckResult]:
    """All map checks."""
    return [check_rasters_exist(ctx), check_raster_content(ctx), check_validity(ctx)]
