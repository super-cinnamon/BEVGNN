"""
query_track_match.py

Matches Qwen-Drive queries to 360 tracker tracks of the same frame: cost 1 - IoU360
between the projected query box and the track box, Hungarian assignment, pairs with
IoU < min_iou rejected (spec §12). Outputs the track id and COCO class per query.

Inputs : query 2D boxes [Q, 4], one frame of MOT tracks (DataFrame), MatchingConfig
Outputs: QueryTrackMatch (track_id [Q], coco_class [Q], iou [Q]; -1 / 0 where unmatched)
Used by: caching/run_matching_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptw_risk.matching.config_schema import MatchingConfig
from ptw_risk.matching.hungarian import assign, assignment_vector
from ptw_risk.matching.iou360 import iou360, mot_to_xyxy


@dataclass
class QueryTrackMatch:
    """Per-query result. track_id / coco_class are -1 for unmatched queries."""

    track_id: np.ndarray    # [Q] int
    coco_class: np.ndarray  # [Q] int
    iou: np.ndarray         # [Q] float, IoU360 of the match (0 if unmatched)


def match_queries_to_tracks(query_boxes_px: np.ndarray, tracks: pd.DataFrame, cfg: MatchingConfig) -> QueryTrackMatch:
    """
    Match one frame's queries to that frame's tracks.

    Args:
        query_boxes_px: [Q, 4] projected query boxes (project_boxes.py), pixels.
        tracks:         MOT rows of this frame (columns track_id, x, y, w, h, cls).
        cfg:            matching config (min IoU, panorama width).

    Returns:
        QueryTrackMatch with arrays of length Q.
    """
    n_queries = len(query_boxes_px)
    iou = iou360(query_boxes_px, mot_to_xyxy(tracks), cfg.equirect_width_px)  # [Q, K]
    rows, cols = assign(1.0 - iou, max_cost=1.0 - cfg.query_track_min_iou)
    track_col = assignment_vector(n_queries, rows, cols)
    matched = track_col >= 0
    track_id = np.full(n_queries, -1, dtype=int)
    coco_class = np.full(n_queries, -1, dtype=int)
    best_iou = np.zeros(n_queries)
    track_id[matched] = tracks["track_id"].to_numpy(int)[track_col[matched]]
    coco_class[matched] = tracks["cls"].to_numpy(int)[track_col[matched]]
    best_iou[matched] = iou[matched, track_col[matched]]
    return QueryTrackMatch(track_id, coco_class, best_iou)
