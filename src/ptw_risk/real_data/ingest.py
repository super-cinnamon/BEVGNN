"""
ingest.py

Top level of real-data ingestion (spec §18): one GoPro recording -> equirect frames,
telemetry, ego pose, dataset tables, and optional hand labels.

Inputs : IngestRequest (video, scene name, optional label CSV / ego-mask folder),
         RealDataConfig, PathsConfig
Outputs: files under paths.real_root (see write_tables.py, hand_labels.py)
Used by: scripts/ingest_real.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.io.parquet_io import write_table
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.real_data.config_schema import RealDataConfig
from ptw_risk.real_data.ego_pose import ego_pose_table
from ptw_risk.real_data.export_equirect import export_equirect, frame_times_s, run_command
from ptw_risk.real_data.hand_labels import import_ego_masks, read_label_csv
from ptw_risk.real_data.telemetry import build_gpmf_extract_command, read_telemetry
from ptw_risk.real_data.write_tables import CHANNEL, write_real_tables

log = get_logger(__name__)


@dataclass(frozen=True)
class IngestRequest:
    """One recording to ingest."""

    video_path: Path
    scene_name: str
    labels_csv: Optional[Path] = None
    ego_mask_dir: Optional[Path] = None


def extract_telemetry(request: IngestRequest, cfg: RealDataConfig, work_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Copy the GPMF track out of the video with ffmpeg and parse it into (gps, imu)."""
    gpmf_path = work_dir / f"{request.scene_name}.gpmf"
    run_command(build_gpmf_extract_command(request.video_path, gpmf_path, cfg))
    return read_telemetry(gpmf_path, cfg)


def import_hand_labels(request: IngestRequest, cfg: RealDataConfig, real_root: Path) -> None:
    """Write risky-moment events and ego masks when they are provided."""
    if request.labels_csv is not None:
        events = read_label_csv(request.labels_csv, cfg)
        write_table(events, real_root / "ext" / "event" / f"{request.scene_name}.parquet")
    if request.ego_mask_dir is not None:
        index = import_ego_masks(request.ego_mask_dir, request.scene_name, cfg, real_root)
        write_table(index, real_root / "ext" / "ego_mask" / f"{request.scene_name}.parquet")


def ingest_recording(request: IngestRequest, cfg: RealDataConfig, paths: PathsConfig) -> None:
    """
    Ingest one GoPro recording into paths.real_root.

    Steps: equirect frames at 10 Hz -> GPMF telemetry -> ego pose per frame -> tables ->
    hand labels.
    """
    real_root = paths.real_root
    frame_dir = real_root / "samples" / CHANNEL / request.scene_name
    frames = export_equirect(request.video_path, frame_dir, cfg)
    gps, imu = extract_telemetry(request, cfg, real_root / "work")
    poses = ego_pose_table(gps, frame_times_s(len(frames), cfg.sample_rate_hz), cfg)
    write_real_tables(request.scene_name, [str(f.relative_to(real_root)) for f in frames], poses, imu, cfg, real_root)
    import_hand_labels(request, cfg, real_root)
    write_run_config({"real_data": cfg}, real_root / "work" / request.scene_name)
    log.info("ingested %s: %d frames", request.scene_name, len(frames))
