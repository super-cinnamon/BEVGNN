"""
swap_detector.py

Points the 360 tracker at our fine-tuned YOLO weights (spec §11). The official code loads a
hard-coded "yolo12n.pt"; tracker_entry.py replaces the predictor with the weights chosen
here. Ego-class detections (ego_rider, ego_vehicle, YOLO indices 80 and 81) are dropped
before tracking by passing only non-ego classes to the official class filter.

Inputs : PathsConfig, TrackerConfig, YoloFinetuneConfig, ego class names
Outputs: weights path, list of YOLO class indices to track
Used by: run_tracker.py, scripts/run_tracker.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.config import PathsConfig
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.coco_ids import ego_yolo_indices
from ptw_risk.tracking.config_schema import TrackerConfig, YoloFinetuneConfig

log = get_logger(__name__)


def select_weights(paths: PathsConfig, yolo_cfg: YoloFinetuneConfig, use_finetuned: bool) -> str:
    """
    Detector weights for the tracker.

    Args:
        paths: project paths (`yolo_weights` = fine-tuned checkpoint).
        yolo_cfg: fine-tuning config (`base_weights` = the tracker's original model).
        use_finetuned: True after fine-tuning (milestone M6 compares both).

    Returns:
        Path or Ultralytics model name, as a string.
    """
    if not use_finetuned:
        return yolo_cfg.base_weights
    weights = Path(paths.yolo_weights)
    if not weights.exists():
        raise FileNotFoundError(f"fine-tuned YOLO weights not found: {weights} (run scripts/finetune_yolo.py)")
    log.info("tracker detector swapped to %s", weights)
    return str(weights)


def tracked_classes(cfg: TrackerConfig, ego_classes: list[str]) -> list[int]:
    """
    YOLO class indices passed to the tracker's class filter, with ego classes removed.

    Args:
        cfg: tracker config (`track_yolo_classes`).
        ego_classes: dataset/categories.yaml `ego_yolo_classes`.

    Returns:
        Sorted list of indices.
    """
    ego = set(ego_yolo_indices(ego_classes))
    dropped = sorted(set(cfg.track_yolo_classes) & ego)
    if dropped:
        log.warning("ego classes %s removed from track_yolo_classes", dropped)
    return sorted(set(cfg.track_yolo_classes) - ego)
