"""
scene_context.py

Everything known about one scene once its raw data is converted, shared by the table
builders (nuscenes_tables/, ext_tables/) so that each builder is a small pure function.

Inputs : raw scene, converted agent table, poses, calibrations
Outputs: SceneContext dataclass
Used by: export_scene.py, nuscenes_tables/
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ptw_risk.export.channels import FaceCalibration


@dataclass
class SceneContext:
    """Converted data of one scene."""

    scene_name: str
    scene_tok: str
    split: str
    meta: dict[str, Any]
    frames: list[dict[str, Any]]            # selected sample frames (raw)
    sample_toks: list[str]                  # same order as frames
    t_us: list[int]                         # same order as frames
    poses: list[np.ndarray]                 # [4, 4] global-from-ego per frame
    calibs: list[FaceCalibration]
    agent_state: pd.DataFrame               # AGENT_STATE_COLUMNS
    roles: dict[int, str]                   # actor id -> raw role
    scene_dir: Path                         # raw scene folder
    visibility: pd.DataFrame | None = None  # VISIBILITY_COLUMNS
    files: dict[tuple[int, str], str] = field(default_factory=dict)  # (frame, channel) -> relative path

    @property
    def ego_actor_id(self) -> int:
        """CARLA id of the ego actor."""
        return int(self.meta["ego"]["actor_id"])

    def keyframe(self, index: int, keyframe_every: int) -> bool:
        """True for every `keyframe_every`-th sample (2 Hz keyframes, spec §4)."""
        return index % keyframe_every == 0
