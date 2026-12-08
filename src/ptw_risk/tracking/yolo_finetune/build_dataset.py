"""
build_dataset.py

Builds an Ultralytics YOLO dataset from rendered frames of every format (spec §11):
COCO classes for agents (via dataset/categories.yaml coco_id of each actor's fine class)
plus `ego_rider` and `ego_vehicle` boxes taken from the ego masks.

Layout written under <out_dir>:
    images/{train,val}/<name>.jpg   symlinks to the rendered images
    labels/{train,val}/<name>.txt   one "class cx cy w h" line per box (normalised)
    data.yaml                       class names (COCO-80 then ego classes)

On panoramas (formats listed in `panorama_formats`) an object crossing the seam is split
into two boxes, one at each image edge, since YOLO boxes cannot wrap.

Inputs : YoloItem list (image, instance PNG, ego mask PNG, actor -> COCO id), configs
Outputs: dataset folder; number of label lines
Used by: scripts/finetune_yolo.py
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ptw_risk.common.geometry.boxes2d import box_from_mask
from ptw_risk.common.io.mask_io import read_instance_png, read_mask
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.coco_ids import coco_id_to_yolo_index, ego_yolo_indices, yolo_class_names
from ptw_risk.tracking.config_schema import YoloFinetuneConfig

log = get_logger(__name__)


@dataclass(frozen=True)
class YoloItem:
    """One rendered view: image, its instance and ego masks, actor id -> COCO category id."""

    image_path: Path
    instance_path: Path
    ego_mask_path: Path
    coco_of_actor: dict[int, int]
    scene: str
    format_name: str


def split_mask_at_seam(mask: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """
    Split a panorama mask that touches both the left and right edges into two parts.

    Args:
        mask: [H, W] bool.

    Returns:
        List of (sub-mask, column offset); one entry when no split is needed.
    """
    columns = mask.any(axis=0)
    if not (columns[0] and columns[-1]) or columns.all():
        return [(mask, 0)]
    first_gap = int(np.argmin(columns))  # first empty column after the left part
    return [(mask[:, :first_gap], 0), (mask[:, first_gap:], first_gap)]


def mask_boxes(mask: np.ndarray, split_at_seam: bool) -> list[np.ndarray]:
    """
    Tight boxes [x1, y1, x2, y2] (pixels) of a mask, split at the seam on panoramas.
    """
    parts = split_mask_at_seam(mask) if split_at_seam else [(mask, 0)]
    boxes = []
    for part, offset in parts:
        box = box_from_mask(part)
        if box is not None:
            boxes.append(box + np.array([offset, 0, offset, 0], dtype=float))
    return boxes


def yolo_line(class_index: int, box: np.ndarray, width_px: int, height_px: int) -> str:
    """
    One YOLO label line.

    Example:
        >>> yolo_line(2, np.array([10., 20., 30., 60.]), 100, 100)
        '2 0.200000 0.400000 0.200000 0.400000'
    """
    cx, cy = (box[0] + box[2]) / 2.0 / width_px, (box[1] + box[3]) / 2.0 / height_px
    w, h = (box[2] - box[0]) / width_px, (box[3] - box[1]) / height_px
    return f"{class_index} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def big_enough(box: np.ndarray, min_box_px: int) -> bool:
    """True if both box sides are at least `min_box_px` pixels."""
    return (box[2] - box[0]) >= min_box_px and (box[3] - box[1]) >= min_box_px


def agent_lines(instance_ids: np.ndarray, coco_of_actor: dict[int, int], cfg: YoloFinetuneConfig,
                split_at_seam: bool) -> list[str]:
    """
    Label lines of the non-ego agents visible in one view.

    Args:
        instance_ids: [H, W] actor ids (0 / unknown ids ignored).
        coco_of_actor: actor id -> COCO category id (ego actors must not be listed).
        cfg: thresholds; split_at_seam: panorama handling.
    """
    height, width = instance_ids.shape
    lines = []
    for actor_id, coco_id in coco_of_actor.items():
        mask = instance_ids == actor_id
        if mask.sum() < cfg.min_visible_px:
            continue
        for box in mask_boxes(mask, split_at_seam):
            if big_enough(box, cfg.min_box_px):
                lines.append(yolo_line(coco_id_to_yolo_index(coco_id), box, width, height))
    return lines


def ego_lines(ego_mask: np.ndarray, ego_classes: list[str], cfg: YoloFinetuneConfig, split_at_seam: bool) -> list[str]:
    """
    Label lines of the ego rider and ego vehicle (ego mask values from the config).

    Args:
        ego_mask: [H, W] values 0 none, 1 ego_vehicle, 2 ego_rider (export/ego_masks.py).
        ego_classes: names in YOLO order (dataset/categories.yaml `ego_yolo_classes`).
    """
    height, width = ego_mask.shape
    lines = []
    for name, index in zip(ego_classes, ego_yolo_indices(ego_classes)):
        for box in mask_boxes(ego_mask == cfg.ego_mask_values[name], split_at_seam):
            if big_enough(box, cfg.min_box_px):
                lines.append(yolo_line(index, box, width, height))
    return lines


def item_lines(item: YoloItem, ego_classes: list[str], cfg: YoloFinetuneConfig) -> list[str]:
    """All label lines of one view (agents, then ego)."""
    _, instance_ids = read_instance_png(item.instance_path)
    split = item.format_name in cfg.panorama_formats
    return agent_lines(instance_ids, item.coco_of_actor, cfg, split) + ego_lines(read_mask(item.ego_mask_path),
                                                                                ego_classes, cfg, split)


def split_scenes(scenes: list[str], val_fraction: float, seed: int) -> set[str]:
    """Scenes of the validation split (by scene, so frames of one scene never leak)."""
    unique = sorted(set(scenes))
    rng = np.random.default_rng(seed)
    count = int(round(val_fraction * len(unique)))
    return set(rng.choice(unique, size=count, replace=False).tolist()) if count else set()


def write_item(item: YoloItem, lines: list[str], out_dir: Path, split: str) -> None:
    """Symlink the image and write its label file."""
    name = f"{item.format_name}_{item.scene}_{Path(item.image_path).stem}"
    image_dst = out_dir / "images" / split / f"{name}{Path(item.image_path).suffix}"
    label_dst = out_dir / "labels" / split / f"{name}.txt"
    image_dst.parent.mkdir(parents=True, exist_ok=True)
    label_dst.parent.mkdir(parents=True, exist_ok=True)
    if image_dst.is_symlink() or image_dst.exists():
        image_dst.unlink()
    os.symlink(Path(item.image_path).resolve(), image_dst)
    label_dst.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_data_yaml(out_dir: Path, ego_classes: list[str]) -> Path:
    """Ultralytics data.yaml (paths relative to out_dir)."""
    names = yolo_class_names(ego_classes)
    data = {"path": str(out_dir.resolve()), "train": "images/train", "val": "images/val",
            "names": {i: n for i, n in enumerate(names)}}
    path = out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def build_yolo_dataset(items: list[YoloItem], ego_classes: list[str], cfg: YoloFinetuneConfig, out_dir: Path) -> Path:
    """
    Write the whole dataset.

    Args:
        items: views of all formats.
        ego_classes: ego class names in YOLO order.
        cfg: fine-tuning config.
        out_dir: dataset folder.

    Returns:
        Path of data.yaml.
    """
    out_dir = Path(out_dir)
    val_scenes = split_scenes([i.scene for i in items], cfg.val_fraction, cfg.seed)
    total = 0
    for item in items:
        lines = item_lines(item, ego_classes, cfg)
        write_item(item, lines, out_dir, "val" if item.scene in val_scenes else "train")
        total += len(lines)
    log.info("YOLO dataset: %d images, %d boxes, %d val scenes -> %s", len(items), total, len(val_scenes), out_dir)
    return write_data_yaml(out_dir, ego_classes)
