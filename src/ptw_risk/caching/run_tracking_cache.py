"""
run_tracking_cache.py

Runs the 360 tracker over a scene's equirect frames and stores its MOT output (spec §14).
The tracker runner is injected (adapters.py wraps tracking/run_tracker.py). MOT frame k
(1-based) is the k-th sample of the scene in time order.

Inputs : scene name, runner `scene_name -> MOT DataFrame`
Outputs: MOT text file (common/io/mot_io.py)
Used by: caching/stage2.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from ptw_risk.common.io.mot_io import write_mot
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)

TrackerRunner = Callable[[str], pd.DataFrame]


def run_tracking_cache(scene_name: str, track_scene: TrackerRunner, out_path: Path) -> Path:
    """
    Track one scene and write the MOT file.

    Args:
        scene_name:  scene to track.
        track_scene: runner returning MOT rows (common/io/mot_io.MOT_COLUMNS).
        out_path:    tracking_cache_path of the scene.

    Returns:
        out_path.
    """
    tracks = track_scene(scene_name)
    write_mot(tracks, out_path)
    log.info("cached %d track boxes of %s to %s", len(tracks), scene_name, out_path)
    return Path(out_path)
