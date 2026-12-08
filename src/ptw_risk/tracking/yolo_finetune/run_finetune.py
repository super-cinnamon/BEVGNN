"""
run_finetune.py

Top-level YOLO fine-tuning entry (spec §11): collect views of all formats, write the YOLO
dataset, then (unless build_only) fine-tune and copy the weights to paths.yolo_weights.

Inputs : build_only flag
Outputs: data.yaml path (build_only) or fine-tuned weights path
Used by: scripts/finetune_yolo.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.config import load_paths, write_run_config
from ptw_risk.common.dataset_config import load_categories
from ptw_risk.tracking.config_schema import load_yolo_config
from ptw_risk.tracking.yolo_finetune.build_dataset import build_yolo_dataset
from ptw_risk.tracking.yolo_finetune.collect_items import collect_items


def run_finetune(build_only: bool) -> Path:
    """
    Build the dataset and optionally fine-tune.

    Returns:
        data.yaml when build_only, else the fine-tuned weights path.
    """
    from ptw_risk.tracking.yolo_finetune.train import train_yolo

    paths, cfg, categories = load_paths(), load_yolo_config(), load_categories()
    dataset_dir = Path(paths.cache_root) / cfg.dataset_subdir
    data_yaml = build_yolo_dataset(collect_items(paths, cfg, categories), categories.ego_yolo_classes, cfg, dataset_dir)
    if build_only:
        return data_yaml
    run_dir = Path(paths.runs_root) / cfg.runs_subdir
    write_run_config({"yolo_finetune": cfg}, run_dir)
    return train_yolo(data_yaml, cfg, run_dir, Path(paths.yolo_weights))
