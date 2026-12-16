"""dataset.py: keyframes, mixing ratio, annotation -> ego box, table source."""
from collections import Counter

import numpy as np
import torch

from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.geometry.rotations import yaw_to_quaternion
from ptw_risk.perception.dataset import (Stage1Dataset, TableSource, TargetVocab, annotation_to_ego_box, load_tables,
                                         mixed_epoch_index, select_keyframes)


def test_select_keyframes_flag_and_fallback():
    rows = [{"token": f"t{i}", "scene_token": "s", "timestamp": i, "is_keyframe": i % 5 == 0} for i in range(11)]
    assert select_keyframes(rows, 5) == ["t0", "t5", "t10"]
    rows = [{"token": f"{s}{i}", "scene_token": s, "timestamp": i} for s in "ab" for i in range(7)]
    assert select_keyframes(rows, 5) == ["a0", "a5", "b0", "b5"]


def test_mixed_epoch_index_ratio_and_no_repeats():
    index = mixed_epoch_index(100, 50, 0.3, 60, np.random.default_rng(0))
    counts = Counter(src for src, _ in index)
    assert counts == {"carla": 42, "nuscenes": 18}
    carla = [i for s, i in index if s == "carla"]
    assert len(set(carla)) == len(carla)
    assert all(s == "carla" for s, _ in mixed_epoch_index(10, 0, 0.3, 10, np.random.default_rng(0)))


def test_annotation_to_ego_box_hand_computed():
    # Ego at (100, 50) facing +y (yaw 90 deg). A car at (100, 60) facing -x (yaw 180 deg) moving
    # at 2 m/s along -x. In the ego frame: 10 m ahead, yaw +90 deg, velocity (0, 2) (to the left).
    ego = {"translation": [100.0, 50.0, 0.0], "rotation": list(yaw_to_quaternion(np.pi / 2))}
    ann = {"translation": [100.0, 60.0, 0.75], "size": [1.8, 4.5, 1.5], "rotation": list(yaw_to_quaternion(np.pi)),
           "velocity": [-2.0, 0.0, 0.0]}
    b = annotation_to_ego_box(ann, ego)
    assert np.allclose(b[:3], [10.0, 0.0, 0.75]) and np.allclose(b[3:6], [1.8, 4.5, 1.5])
    assert np.allclose(b[6:8], [1.0, 0.0], atol=1e-9) and np.allclose(b[8:], [0.0, 2.0], atol=1e-9)


def write_tables(root):
    q = list(yaw_to_quaternion(0.0))
    write_json([], root / "calibrated_sensor.json")
    write_json([{"token": f"s{i}", "scene_token": "sc", "timestamp": i, "is_keyframe": i == 0} for i in range(3)],
               root / "sample.json")
    write_json([{"token": f"sd{i}", "sample_token": f"s{i}", "ego_pose_token": f"e{i}"} for i in range(3)],
               root / "sample_data.json")
    write_json([{"token": f"e{i}", "translation": [0, 0, 0], "rotation": q} for i in range(3)], root / "ego_pose.json")
    write_json([{"token": "c1", "name": "motorcycle"}, {"token": "c2", "name": "ego.motorcycle"}], root / "category.json")
    write_json([{"token": "a1", "name": "cycle.with_rider"}], root / "attribute.json")
    write_json([{"token": "i1", "category_token": "c1"}, {"token": "i2", "category_token": "c2", "is_ego": True}],
               root / "instance.json")
    write_json([{"token": "n1", "sample_token": "s0", "instance_token": "i1", "translation": [5, 1, 0.7],
                 "size": [0.8, 2.0, 1.4], "rotation": q, "attribute_tokens": ["a1"]},
                {"token": "n2", "sample_token": "s0", "instance_token": "i2", "translation": [0, 0, 0.7],
                 "size": [0.8, 2.0, 1.4], "rotation": q}], root / "sample_annotation.json")


def test_table_source_and_dataset(tmp_path):
    write_tables(tmp_path)
    vocab = TargetVocab({"motorcycle": 4, "ego.motorcycle": 4}, ["cycle.with_rider", "cycle.without_rider"])
    source = TableSource("carla", load_tables(tmp_path), vocab, lambda token: [], None, 5)
    assert len(source) == 1
    sample = source.load(0)
    assert sample.targets.labels.tolist() == [4, 4] and sample.targets.is_ego.tolist() == [False, True]
    assert sample.targets.attrs[0].tolist() == [1.0, 0.0]
    assert torch.allclose(sample.targets.boxes[0, :2], torch.tensor([5.0, 1.0]))
    dataset = Stage1Dataset(source, None, 0.3, 4, seed=0)
    assert len(dataset) == 4 and dataset[0].sample_token == "s0"


def test_fully_occluded_boxes_dropped():
    from ptw_risk.perception.dataset import build_targets
    q = list(yaw_to_quaternion(0.0))
    tables = {"instance": {"i1": {"category_token": "c1"}, "i2": {"category_token": "c2", "is_ego": True}},
              "category": {"c1": {"name": "motorcycle"}, "c2": {"name": "ego.motorcycle"}}, "attribute": {}}
    vocab = TargetVocab({"motorcycle": 4, "ego.motorcycle": 4}, ["cycle.with_rider"])
    ego_pose = {"translation": [0, 0, 0], "rotation": q}
    box = {"size": [0.8, 2.0, 1.4], "rotation": q}
    anns = [{"instance_token": "i1", "translation": [5, 0, 0.7], "visible_px": 0, **box},   # hidden
            {"instance_token": "i1", "translation": [9, 0, 0.7], "visible_px": 3, **box},   # a bit visible
            {"instance_token": "i1", "translation": [7, 0, 0.7], **box},                    # no field (nuScenes)
            {"instance_token": "i2", "translation": [0, 0, 0.7], "visible_px": 0, **box}]   # the ego
    kept = build_targets(anns, ego_pose, tables, vocab, min_visible_px=1)
    assert kept.boxes[:, 0].tolist() == [9.0, 7.0, 0.0]
    assert len(build_targets(anns, ego_pose, tables, vocab, min_visible_px=0).labels) == 4
