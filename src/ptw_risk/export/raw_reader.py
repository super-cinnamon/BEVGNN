"""
raw_reader.py

Reads one raw per-scene folder written by `generation/` (layout: common/raw_format.py)
and selects the frames that become dataset samples (10 Hz, first frames dropped).
Values stay in CARLA's left-handed convention here; conversion happens in
actor_conversion.py.

Inputs : <raw_root>/<scene_name>/ folder
Outputs: RawScene (meta dict, frames list, events, collisions)
Used by: export_scene.py, export_dataset.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ptw_risk.common.io.json_io import read_json, read_jsonl
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.raw_format import (COLLISIONS_FILE, EVENTS_FILE, FRAMES_FILE, SCENE_META_FILE)
from ptw_risk.export.config_schema import ExportConfig

log = get_logger(__name__)


@dataclass
class RawScene:
    """Content of one raw scene folder (CARLA convention)."""

    scene_dir: Path
    meta: dict[str, Any]
    frames: list[dict[str, Any]]
    events: list[dict[str, Any]]
    collisions: list[dict[str, Any]]

    @property
    def name(self) -> str:
        """Scene name (from scene_meta.json)."""
        return str(self.meta["scene_name"])

    @property
    def ego_actor_id(self) -> int:
        """CARLA actor id of the ego motorcycle."""
        return int(self.meta["ego"]["actor_id"])


def list_raw_scenes(raw_root: Path) -> list[Path]:
    """Sorted scene folders under `raw_root` (those containing scene_meta.json)."""
    return sorted(p.parent for p in Path(raw_root).glob(f"*/{SCENE_META_FILE}"))


def read_scene_meta(scene_dir: Path) -> dict[str, Any]:
    """Read scene_meta.json of a raw scene."""
    return read_json(Path(scene_dir) / SCENE_META_FILE)


def read_raw_scene(scene_dir: Path) -> RawScene:
    """
    Read every raw file of one scene. Missing events / collisions files give empty lists.

    Args:
        scene_dir: raw scene folder.

    Returns:
        RawScene with frames sorted by frame number.
    """
    scene_dir = Path(scene_dir)
    frames = sorted(read_jsonl(scene_dir / FRAMES_FILE), key=lambda f: f["frame"])
    events = read_json(scene_dir / EVENTS_FILE) if (scene_dir / EVENTS_FILE).exists() else []
    collisions = read_jsonl(scene_dir / COLLISIONS_FILE) if (scene_dir / COLLISIONS_FILE).exists() else []
    return RawScene(scene_dir, read_scene_meta(scene_dir), frames, events, collisions)


def tick_stride(meta: dict[str, Any], cfg: ExportConfig) -> int:
    """Number of simulator ticks per dataset sample (1 when the simulator runs at 10 Hz)."""
    return max(1, int(round(cfg.sample_period_s / float(meta["fixed_delta_seconds"]))))


def select_sample_frames(scene: RawScene, cfg: ExportConfig) -> list[dict[str, Any]]:
    """
    Frames that become samples: every `stride`-th tick, then the first
    `drop_first_frames` dropped (spec §6.2: frame 0 is unreliable).

    Args:
        scene: raw scene.
        cfg:   export config.

    Returns:
        Selected frame objects, in time order.
    """
    stride = tick_stride(scene.meta, cfg)
    selected = scene.frames[::stride][cfg.drop_first_frames:]
    log.debug("scene %s: %d ticks -> %d samples", scene.name, len(scene.frames), len(selected))
    return selected
