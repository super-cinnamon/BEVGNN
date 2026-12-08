"""
train.py

Fine-tunes YOLOv12 (same version and size as the tracker: ultralytics==8.3.161,
yolo12n.pt) on the dataset written by build_dataset.py (spec §11). Ultralytics is imported
lazily and its version is checked against the pinned one.

Inputs : data.yaml, YoloFinetuneConfig, output folder
Outputs: best weights path (copy to paths.yolo_weights for the tracker)
Used by: scripts/finetune_yolo.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.config_schema import YoloFinetuneConfig

log = get_logger(__name__)


def check_ultralytics_version(pinned: str) -> None:
    """Fail when the installed Ultralytics is not the pinned version."""
    import ultralytics

    if ultralytics.__version__ != pinned:
        raise RuntimeError(f"ultralytics {ultralytics.__version__} installed, {pinned} pinned "
                           "(configs/tracking/yolo_finetune.yaml); results would not match the tracker")


def train_yolo(data_yaml: Path, cfg: YoloFinetuneConfig, out_dir: Path, weights_dst: Path) -> Path:
    """
    Fine-tune and copy the best checkpoint to `weights_dst`.

    Args:
        data_yaml: from build_dataset.build_yolo_dataset.
        cfg: fine-tuning config.
        out_dir: Ultralytics project folder.
        weights_dst: final weights path (paths.yolo_weights).

    Returns:
        weights_dst.
    """
    check_ultralytics_version(cfg.ultralytics_version)
    from ultralytics import YOLO

    model = YOLO(cfg.base_weights)
    results = model.train(data=str(data_yaml), epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch, lr0=cfg.lr0,
                          seed=cfg.seed, project=str(out_dir), name="finetune", exist_ok=True)
    best = Path(results.save_dir) / "weights" / "best.pt"
    Path(weights_dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, weights_dst)
    log.info("fine-tuned YOLO weights: %s", weights_dst)
    return Path(weights_dst)
