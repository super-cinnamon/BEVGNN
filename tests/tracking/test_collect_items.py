"""yolo_finetune/collect_items.py on a tiny export + formats layout."""
import dataclasses

import numpy as np

from ptw_risk.common.config import load_paths
from ptw_risk.common.dataset_config import load_categories
from ptw_risk.common.io.image_io import write_image
from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.io.mask_io import write_mask
from ptw_risk.tracking.config_schema import load_yolo_config
from ptw_risk.tracking.yolo_finetune.collect_items import collect_items, scene_of_stem


def test_scene_of_stem():
    assert scene_of_stem("s01__CUBE_F__000003") == "s01"


def test_collect_items(tmp_path):
    tables = tmp_path / "v2.0"
    write_json([{"token": "c1", "name": "truck"}, {"token": "c2", "name": "ego.motorcycle"}], tables / "category.json")
    write_json([{"token": "sa", "scene_token": "sc"}], tables / "sample.json")
    write_json([{"token": "sc", "name": "s01"}], tables / "scene.json")
    write_json([{"token": "a1", "sample_token": "sa"}], tables / "sample_annotation.json")
    write_json([{"token": "i1", "category_token": "c1", "actor_id": 42, "is_ego": False, "first_annotation_token": "a1"},
                {"token": "i2", "category_token": "c2", "actor_id": 7, "is_ego": True, "first_annotation_token": ""}],
               tables / "instance.json")
    view = tmp_path / "formats" / "equirect" / "budget"
    write_image(np.zeros((4, 8, 3), np.uint8), view / "IMG_PANORAMA" / "s01__CUBE_F__000001.jpg")
    write_image(np.zeros((4, 8, 3), np.uint8), view / "IMG_PANORAMA" / "s01__CUBE_F__000002.jpg")
    for prefix in ("INST", "EGO"):
        write_mask(np.zeros((4, 8), np.uint8), view / f"{prefix}_PANORAMA" / "s01__CUBE_F__000001.png")
    paths = dataclasses.replace(load_paths(), data_root=tmp_path)
    cfg = dataclasses.replace(load_yolo_config(), formats=["equirect"])
    items = collect_items(paths, cfg, load_categories())
    assert len(items) == 1  # frame 2 has no masks
    assert items[0].coco_of_actor == {42: 8} and items[0].scene == "s01" and items[0].format_name == "equirect"
