"""
export_equirect.py

GoPro 360 video -> horizon-levelled equirectangular JPEG frames at 10 Hz (spec §18),
named <frame:06d>.jpg with frame k at t = k / sample_rate_hz.

Recommended input: an equirect MP4 exported by GoPro Player with horizon levelling on
(the camera's IMU levels the horizon; spec §4: world level, ego body tilts in the image).
Raw .360 files (two EAC streams) are converted with ffmpeg's v360 filter, which does NOT
level the horizon. VERIFY (spec §22): roll-only vs roll + pitch levelling by GoPro.

Inputs : video path, output folder, RealDataConfig
Outputs: JPEG frames; the ffmpeg command (pure builder, unit-tested)
Used by: real_data/ingest.py
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.real_data.config_schema import RealDataConfig

log = get_logger(__name__)

FRAME_PATTERN = "%06d.jpg"
# ffmpeg's JPEG quality scale: 2 (best) .. 31 (worst).
QSCALE_BEST, QSCALE_WORST = 2, 31


def jpeg_quality_to_qscale(quality: int) -> int:
    """
    Map a 0..100 JPEG quality to ffmpeg's -q:v scale (2 best .. 31 worst), linearly.

    Example:
        100 -> 2, 0 -> 31, 95 -> 3.
    """
    span = QSCALE_WORST - QSCALE_BEST
    return int(round(QSCALE_BEST + (100 - quality) / 100.0 * span))


def build_video_filter(cfg: RealDataConfig) -> str:
    """
    ffmpeg filter graph: projection conversion (if needed), yaw offset, resampling, size.

    Returns:
        A -filter_complex string ending in the labelled output [out].
    """
    steps = []
    if cfg.input_projection == "gopro_eac":
        steps.append(cfg.gopro_eac_filter)
    else:
        steps.append("[0:v:0]null")
    if cfg.yaw_offset_deg != 0.0:
        steps.append(f"v360=input=e:output=e:yaw={cfg.yaw_offset_deg}")
    steps.append(f"fps={cfg.sample_rate_hz}")
    steps.append(f"scale={cfg.equirect_width_px}:{cfg.equirect_height_px}")
    return ",".join(steps) + "[out]"


def build_ffmpeg_command(video_path: Path, out_dir: Path, cfg: RealDataConfig) -> list[str]:
    """
    Full ffmpeg command writing <out_dir>/000000.jpg, 000001.jpg, ...

    Args:
        video_path: GoPro video (.mp4 equirect or .360).
        out_dir:    frame folder.
        cfg:        real-data config.
    """
    return [cfg.ffmpeg_bin, "-hide_banner", "-y", "-i", str(video_path),
            "-filter_complex", build_video_filter(cfg), "-map", "[out]",
            "-q:v", str(jpeg_quality_to_qscale(cfg.jpeg_quality)), "-start_number", "0",
            str(out_dir / FRAME_PATTERN)]


def run_command(command: list[str]) -> None:
    """Run an external command, raising with its stderr on failure."""
    log.info("running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {result.stderr[-2000:]}")


def frame_times_s(n_frames: int, sample_rate_hz: float) -> np.ndarray:
    """Time of each exported frame [n_frames], seconds since the start of the video."""
    return np.arange(n_frames) / sample_rate_hz


def export_equirect(video_path: Path, out_dir: Path, cfg: RealDataConfig) -> list[Path]:
    """
    Export the frames of one video.

    Returns:
        Sorted list of written frame paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    run_command(build_ffmpeg_command(video_path, out_dir, cfg))
    frames = sorted(out_dir.glob("*.jpg"))
    log.info("exported %d equirect frames to %s", len(frames), out_dir)
    return frames
