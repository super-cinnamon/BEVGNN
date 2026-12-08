"""
run_tracker.py

Calls external/360_object_tracking in its isolated conda environment (envs/tracker.yml)
through a subprocess (spec §11). Input: a folder of equirectangular frames of one scene;
output: a MOT text file whose `cls` column holds COCO category ids (converted from the
detector's YOLO indices after the run).

Inputs : frames folder, output path, PathsConfig, TrackerConfig, weights, tracked classes
Outputs: MOT file (common/io/mot_io.py format)
Used by: scripts/run_tracker.py, caching/run_tracking_cache.py
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from ptw_risk.common.config import PathsConfig
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.tracking.coco_ids import yolo_index_to_coco_id
from ptw_risk.tracking.config_schema import TrackerConfig
from ptw_risk.tracking.mot_io import read_mot, write_mot

log = get_logger(__name__)

ENTRY_SCRIPT = Path(__file__).with_name("tracker_entry.py")


@dataclass(frozen=True)
class TrackerJob:
    """One tracking run: frames in, MOT file out, detector weights, YOLO classes to track."""

    frames_dir: Path
    out_mot: Path
    weights: str
    classes: list[int]


def option_args(cfg: TrackerConfig) -> list[str]:
    """Detection / tracking options forwarded to tracker_entry.py."""
    return [
        "--frame-glob", cfg.frame_glob,
        "--tracker-type", cfg.tracker_type,
        "--reid-checkpoint", cfg.reid_checkpoint,
        "--fov", str(cfg.fov_deg),
        "--thetas", *[str(t) for t in cfg.thetas_deg],
        "--phis", *[str(p) for p in cfg.phis_deg],
        "--sub-image-px", str(cfg.sub_image_px),
        "--score-threshold", str(cfg.score_threshold),
        "--nms-threshold", str(cfg.nms_threshold),
        "--prevent-different-classes-match", str(int(cfg.prevent_different_classes_match)),
        "--match-across-boundary", str(int(cfg.match_across_boundary)),
    ]


def build_tracker_command(job: TrackerJob, paths: PathsConfig, cfg: TrackerConfig) -> list[str]:
    """
    The full subprocess command: `conda run -n <env> python tracker_entry.py ...`.

    Args:
        job: what to track.
        paths: project paths (tracker_repo, tracker_env).
        cfg: tracker config.

    Returns:
        argv list.
    """
    return [
        cfg.conda_executable, "run", "--no-capture-output", "-n", paths.tracker_env,
        "python", str(ENTRY_SCRIPT),
        "--repo", str(Path(paths.tracker_repo).resolve()),
        "--frames", str(Path(job.frames_dir).resolve()),
        "--out", str(Path(job.out_mot).resolve()),
        "--weights", job.weights,
        "--classes", *[str(c) for c in job.classes],
        *option_args(cfg),
    ]


def convert_classes_to_coco(mot_path: Path) -> int:
    """
    Rewrite the `cls` column from YOLO indices to COCO category ids, in place.

    Returns:
        Number of rows.
    """
    df = read_mot(mot_path)
    df["cls"] = [yolo_index_to_coco_id(int(c)) for c in df["cls"]]
    write_mot(df, mot_path)
    return len(df)


def run_tracker(job: TrackerJob, paths: PathsConfig, cfg: TrackerConfig) -> Path:
    """
    Run the tracker on one scene and post-process its MOT file.

    Args:
        job: frames, output, weights, classes.
        paths: project paths.
        cfg: tracker config.

    Returns:
        Path of the MOT file.
    """
    Path(job.out_mot).parent.mkdir(parents=True, exist_ok=True)
    command = build_tracker_command(job, paths, cfg)
    log.info("running tracker: %s", " ".join(command))
    subprocess.run(command, check=True, cwd=Path(paths.tracker_repo), timeout=cfg.timeout_s)
    rows = convert_classes_to_coco(Path(job.out_mot))
    log.info("tracker wrote %d rows to %s", rows, job.out_mot)
    return Path(job.out_mot)
