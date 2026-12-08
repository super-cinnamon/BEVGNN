"""
collect_items.py

Lists the rendered views of every format as YoloItem objects for build_dataset.py:
image, instance and ego-mask files written by formats/run.py
(<data_root>/<formats_subdir>/<format>/<condition>/{IMG,INST,EGO}_<VIEW>/<stem>.<ext>,
stem = "<scene>__CUBE_F__<frame>"), and per scene the actor id -> COCO id map from the
exported `instance` / `category` tables (ego instances excluded).

Inputs : PathsConfig, YoloFinetuneConfig, CategoriesConfig
Outputs: list[YoloItem]
Used by: run_finetune.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.config import PathsConfig
from ptw_risk.common.dataset_config import CategoriesConfig
from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.config_schema import YoloFinetuneConfig
from ptw_risk.tracking.yolo_finetune.build_dataset import YoloItem

log = get_logger(__name__)

SCENE_SEPARATOR = "__"


def scene_of_stem(stem: str) -> str:
    """Scene name of a sample file stem "<scene>__CUBE_F__<frame>"."""
    return stem.split(SCENE_SEPARATOR)[0]


def coco_maps_by_scene(tables_dir: Path, categories: CategoriesConfig) -> dict[str, dict[int, int]]:
    """
    actor id -> COCO category id, per scene, for every non-ego instance with a fine class.

    Uses the instance rows' `actor_id`, `is_ego` and the scene name carried by the
    instance's first annotation's sample -> scene (scene `name`).
    """
    coco = {c.name: c.coco_id for c in categories.fine_classes}
    category = {r["token"]: r["name"] for r in read_json(tables_dir / "category.json")}
    sample_scene = {r["token"]: r["scene_token"] for r in read_json(tables_dir / "sample.json")}
    scene_name = {r["token"]: r["name"] for r in read_json(tables_dir / "scene.json")}
    ann_sample = {r["token"]: r["sample_token"] for r in read_json(tables_dir / "sample_annotation.json")}
    maps: dict[str, dict[int, int]] = {}
    for row in read_json(tables_dir / "instance.json"):
        name = category[row["category_token"]]
        if row.get("is_ego") or name not in coco or not row.get("first_annotation_token"):
            continue
        scene = scene_name[sample_scene[ann_sample[row["first_annotation_token"]]]]
        maps.setdefault(scene, {})[int(row["actor_id"])] = coco[name]
    return maps


def items_of_view(view_dir: Path, format_name: str, coco_maps: dict[str, dict[int, int]]) -> list[YoloItem]:
    """YoloItems of one IMG_<VIEW> folder (frames without instance / ego masks are skipped)."""
    root, view = view_dir.parent, view_dir.name.split("_", 1)[1]
    items = []
    for image in sorted(view_dir.glob("*.jpg")):
        inst, ego = root / f"INST_{view}" / f"{image.stem}.png", root / f"EGO_{view}" / f"{image.stem}.png"
        if inst.exists() and ego.exists():
            scene = scene_of_stem(image.stem)
            items.append(YoloItem(image, inst, ego, coco_maps.get(scene, {}), scene, format_name))
    return items


def collect_items(paths: PathsConfig, cfg: YoloFinetuneConfig, categories: CategoriesConfig) -> list[YoloItem]:
    """Every rendered view of every configured format."""
    coco_maps = coco_maps_by_scene(Path(paths.data_root) / cfg.tables_subdir, categories)
    items = []
    for format_name in cfg.formats:
        format_dir = Path(paths.data_root) / cfg.formats_subdir / format_name / cfg.condition
        for view_dir in sorted(format_dir.glob("IMG_*")):
            items += items_of_view(view_dir, format_name, coco_maps)
    log.info("collected %d views over %d formats", len(items), len(cfg.formats))
    return items
