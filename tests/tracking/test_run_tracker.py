"""run_tracker.py command builder, class conversion, swap_detector, tracker_entry helpers."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ptw_risk.common.config import load_paths
from ptw_risk.common.dataset_config import load_categories
from ptw_risk.tracking.coco_ids import coco_id_to_yolo_index, ego_yolo_indices, yolo_index_to_coco_id
from ptw_risk.tracking.config_schema import load_tracker_config, load_yolo_config
from ptw_risk.tracking.mot_io import read_mot, write_mot
from ptw_risk.tracking.run_tracker import ENTRY_SCRIPT, TrackerJob, build_tracker_command, convert_classes_to_coco
from ptw_risk.tracking.swap_detector import select_weights, tracked_classes


def test_coco_ids():
    assert [coco_id_to_yolo_index(i) for i in (1, 2, 3, 4, 6, 8)] == [0, 1, 2, 3, 5, 7]
    assert yolo_index_to_coco_id(79) == 90 and coco_id_to_yolo_index(13) == 11
    assert ego_yolo_indices(["ego_rider", "ego_vehicle"]) == [80, 81]


def test_build_command():
    paths, cfg = load_paths(), load_tracker_config()
    job = TrackerJob(Path("frames"), "s01__*.jpg", Path("out/s.txt"), "w.pt", [0, 2])
    cmd = build_tracker_command(job, paths, cfg)
    assert cmd[:5] == ["conda", "run", "--no-capture-output", "-n", paths.tracker_env]
    assert cmd[5:7] == ["python", str(ENTRY_SCRIPT)]
    i = cmd.index("--thetas")
    assert cmd[i + 1:i + 5] == ["0", "90", "180", "270"]
    assert cmd[cmd.index("--classes") + 1:cmd.index("--classes") + 3] == ["0", "2"]
    assert cmd[cmd.index("--match-across-boundary") + 1] == "1"
    # Every option the builder emits is accepted by the entry script's parser.
    entry = load_entry()
    args = entry.parse_args(cmd[7:])
    assert args.fov == 120 and args.phis == [-10, -10, -10, -10] and args.weights == "w.pt"
    assert args.frame_glob == "s01__*.jpg"


def test_scene_job():
    from ptw_risk.tracking.config_schema import load_tracker_config
    from ptw_risk.tracking.run_tracker import scene_job

    paths = load_paths()
    cfg = load_tracker_config()
    import dataclasses
    cfg = dataclasses.replace(cfg, use_finetuned_detector=False)
    job = scene_job("s01", paths, cfg)
    assert job.frames_dir == paths.data_root / "formats" / "equirect" / "budget" / "IMG_PANORAMA"
    assert job.frame_glob == "s01__*.jpg" and job.weights == "yolo12n.pt" and 80 not in job.classes


def test_convert_classes(tmp_path):
    path = tmp_path / "s.txt"
    write_mot(pd.DataFrame({"frame": [1, 2], "track_id": [1, 1], "x": [0.0, 1.0], "y": [0.0, 0.0],
                            "w": [5.0, 5.0], "h": [5.0, 5.0], "cls": [7, 3]}), path)
    assert convert_classes_to_coco(path) == 2
    assert read_mot(path).cls.tolist() == [8, 4]


def test_swap_detector(tmp_path):
    cfg = load_tracker_config()
    assert tracked_classes(cfg, load_categories().ego_yolo_classes) == [0, 1, 2, 3, 5, 7]
    paths = load_paths()
    assert select_weights(paths, load_yolo_config(), use_finetuned=False) == "yolo12n.pt"
    if not Path(paths.yolo_weights).exists():
        with pytest.raises(FileNotFoundError):
            select_weights(paths, load_yolo_config(), use_finetuned=True)


def load_entry():
    spec = importlib.util.spec_from_file_location("tracker_entry", ENTRY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entry_mot_lines():
    rows = np.array([[10.0, 20.0, 30.0, 60.0, 2, 0.9, 7]])
    assert load_entry().mot_lines(3, rows) == ["3,7,10.00,20.00,20.00,40.00,0.9000,2,-1,-1"]
