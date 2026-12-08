"""
tracking.py

Multi-object tracking metrics on the equirectangular frame (spec §17): IDF1, ID switches
and MOTA with py-motmetrics, against the ground-truth MOT tracks (ego excluded). The
distance between boxes is 1 - IoU360 (common/geometry/boxes2d.py), so boxes crossing the
seam match correctly.

Inputs : ground-truth and hypothesis MOT DataFrames (common/io/mot_io.py), panorama width
Outputs: DataFrame with one row per scene plus an "OVERALL" row
Used by: evaluation/benchmark_report.py, scripts/run_tracker.py reporting (M6)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.boxes2d import iou_360_matrix

METRICS = ["idf1", "num_switches", "mota", "num_frames"]


def xywh_to_xyxy(df: pd.DataFrame) -> np.ndarray:
    """MOT (x, y, w, h) rows -> [K, 4] (x1, y1, x2, y2), pixels."""
    boxes = df[["x", "y", "w", "h"]].to_numpy(dtype=float)
    return np.concatenate([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], axis=1)


def frame_distances(gt: pd.DataFrame, hyp: pd.DataFrame, width_px: int, min_iou: float) -> np.ndarray:
    """[G, H] distance 1 - IoU360, NaN where IoU < min_iou (not matchable)."""
    if len(gt) == 0 or len(hyp) == 0:
        return np.empty((len(gt), len(hyp)))
    dist = 1.0 - iou_360_matrix(xywh_to_xyxy(gt), xywh_to_xyxy(hyp), width_px)
    dist[dist > 1.0 - min_iou] = np.nan
    return dist


def accumulate_scene(gt: pd.DataFrame, hyp: pd.DataFrame, width_px: int, min_iou: float):
    """motmetrics accumulator of one scene (frames from the union of both files)."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=False)
    for frame in sorted(set(gt.frame) | set(hyp.frame)):
        gt_f, hyp_f = gt[gt.frame == frame], hyp[hyp.frame == frame]
        acc.update(gt_f.track_id.tolist(), hyp_f.track_id.tolist(),
                   frame_distances(gt_f, hyp_f, width_px, min_iou), frameid=int(frame))
    return acc


def tracking_metrics(scenes: dict[str, tuple[pd.DataFrame, pd.DataFrame]], width_px: int,
                     min_iou: float) -> pd.DataFrame:
    """
    IDF1, ID switches, MOTA per scene and overall.

    Args:
        scenes:   scene name -> (ground-truth MOT, hypothesis MOT).
        width_px: equirect width W.
        min_iou:  matching threshold (config).
    """
    import motmetrics as mm

    names = list(scenes)
    accs = [accumulate_scene(gt, hyp, width_px, min_iou) for gt, hyp in scenes.values()]
    return mm.metrics.create().compute_many(accs, metrics=METRICS, names=names, generate_overall=True)
