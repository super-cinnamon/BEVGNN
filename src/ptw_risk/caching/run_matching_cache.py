"""
run_matching_cache.py

Matches every sample's queries to the tracker's tracks (query_track_match) and to the
ground truth (query_gt_match), and caches the per-query results (spec §14).

Per sample the cache holds a dict aligned with the FrameQueries rows:
    track_id [Q] int, coco_class [Q] int, iou [Q] float, gt_token [Q] object ("" unmatched)

Inputs : FrameQueries per sample, MOT tracks of the scene, GtSample per sample, MatchingConfig
Outputs: torch file with a list of dicts (one per sample, time order)
Used by: caching/stage2.py, run_graph_cache.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ptw_risk.caching.gt_inputs import GtSample
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import BOX_X, BOX_Y, FrameQueries
from ptw_risk.matching.config_schema import MatchingConfig
from ptw_risk.matching.project_boxes import project_boxes_equirect
from ptw_risk.matching.query_gt_match import match_queries_to_gt
from ptw_risk.matching.query_track_match import match_queries_to_tracks

log = get_logger(__name__)


def match_sample(frame: FrameQueries, tracks: pd.DataFrame, gt: GtSample | None, cfg: MatchingConfig) -> dict:
    """
    Matching results of one sample.

    Args:
        frame:  perception output.
        tracks: MOT rows of this sample's frame.
        gt:     ground truth of the sample, or None (real data: no ground truth).
        cfg:    matching config.

    Returns:
        dict with track_id, coco_class, iou, gt_token (arrays of length Q).
    """
    boxes_px = project_boxes_equirect(frame.boxes, np.asarray(cfg.camera_xyz_m), cfg.equirect_width_px,
                                      cfg.equirect_height_px)
    tracked = match_queries_to_tracks(boxes_px, tracks, cfg)
    gt_token = np.full(len(frame.boxes), "", dtype=object)
    if gt is not None:
        gt_col = match_queries_to_gt(frame.boxes[:, BOX_X:BOX_Y + 1], gt.xy_m, cfg.query_gt_max_dist_m)
        gt_token[gt_col >= 0] = gt.tokens[gt_col[gt_col >= 0]]
    return {"track_id": tracked.track_id, "coco_class": tracked.coco_class, "iou": tracked.iou, "gt_token": gt_token}


def match_scene(frames: list[FrameQueries], tracks: pd.DataFrame, gt: dict[str, GtSample] | None,
                cfg: MatchingConfig) -> list[dict]:
    """
    Matching results of every sample; MOT frame k + 1 belongs to frames[k].

    Returns:
        List of per-sample dicts (match_sample), time order.
    """
    by_frame = dict(tuple(tracks.groupby("frame")))
    empty = tracks.iloc[:0]
    return [match_sample(frame, by_frame.get(k + 1, empty), None if gt is None else gt.get(frame.sample_token), cfg)
            for k, frame in enumerate(frames)]


def run_matching_cache(frames: list[FrameQueries], tracks: pd.DataFrame, gt: dict[str, GtSample] | None,
                       cfg: MatchingConfig, out_path: Path) -> Path:
    """Match a scene and save the results to `out_path` (matching_cache_path)."""
    matches = match_scene(frames, tracks, gt, cfg)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(matches, out_path)
    log.info("cached matching of %d samples to %s", len(matches), out_path)
    return Path(out_path)


def load_matching_cache(path: Path) -> list[dict]:
    """Read a matching cache (list of per-sample dicts)."""
    return torch.load(path, weights_only=False)
