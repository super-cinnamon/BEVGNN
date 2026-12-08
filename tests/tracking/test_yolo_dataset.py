"""yolo_finetune/build_dataset.py: label lines, seam split, ego classes, dataset layout."""
import numpy as np
import yaml

from ptw_risk.common.io.image_io import write_image
from ptw_risk.common.io.mask_io import write_instance_png, write_mask
from ptw_risk.tracking.config_schema import load_yolo_config
from ptw_risk.tracking.yolo_finetune.build_dataset import (YoloItem, build_yolo_dataset, mask_boxes,
                                                          split_mask_at_seam, yolo_line)

CFG = load_yolo_config()
EGO = ["ego_rider", "ego_vehicle"]


def test_yolo_line():
    assert yolo_line(2, np.array([10.0, 20.0, 30.0, 60.0]), 100, 100) == "2 0.200000 0.400000 0.200000 0.400000"


def test_seam_split():
    mask = np.zeros((4, 20), bool)
    mask[1:3, 0:3] = True
    mask[1:3, 17:20] = True
    assert len(split_mask_at_seam(mask)) == 2
    boxes = mask_boxes(mask, split_at_seam=True)
    assert [b.tolist() for b in boxes] == [[0, 1, 3, 3], [17, 1, 20, 3]]
    assert len(mask_boxes(mask, split_at_seam=False)) == 1


def test_build_dataset(tmp_path):
    h, w = 40, 80
    tag = np.zeros((h, w), np.uint8)
    inst = np.zeros((h, w), np.int64)
    inst[5:25, 10:30] = 300  # a car (actor 300)
    ego = np.zeros((h, w), np.uint8)
    ego[30:40, 30:50] = 1  # ego vehicle
    ego[20:30, 35:45] = 2  # ego rider
    write_image(np.zeros((h, w, 3), np.uint8), tmp_path / "src" / "000001.jpg")
    write_instance_png(tag, inst, tmp_path / "src" / "inst.png")
    write_mask(ego, tmp_path / "src" / "ego.png")
    item = YoloItem(tmp_path / "src" / "000001.jpg", tmp_path / "src" / "inst.png", tmp_path / "src" / "ego.png",
                    {300: 3}, "scene_a", "equirect")
    data_yaml = build_yolo_dataset([item], EGO, CFG, tmp_path / "yolo")
    labels = (tmp_path / "yolo" / "labels" / "train" / "equirect_scene_a_000001.txt").read_text().split("\n")
    assert labels[0] == "2 0.250000 0.375000 0.250000 0.500000"  # car -> YOLO index 2
    assert labels[1].startswith("80 ") and labels[2].startswith("81 ")
    names = yaml.safe_load(data_yaml.read_text())["names"]
    assert names[80] == "ego_rider" and names[81] == "ego_vehicle" and len(names) == 82
    assert (tmp_path / "yolo" / "images" / "train" / "equirect_scene_a_000001.jpg").is_symlink()
