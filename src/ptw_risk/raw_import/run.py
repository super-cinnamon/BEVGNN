"""
run.py

Imports nucarla raw scenes into <paths.raw_root> (layout: common/raw_format.py), so that
scripts/export.py can build the dataset from them. JSON files are converted; images,
instance masks, the recorder log and the OpenDRIVE maps are symlinked.

Inputs : <source_root>/scenes/<scene>/, <source_root>/maps/<town>.xodr, RawImportConfig
Outputs: <raw_root>/<scene>/ and <raw_root>/maps/<town>.xodr
Used by: scripts/import_nucarla.py
"""
from __future__ import annotations

import os
from pathlib import Path

from ptw_risk.common.io.json_io import read_json, read_jsonl, write_json, write_jsonl
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.raw_format import (COLLISIONS_FILE, EVENTS_FILE, FRAMES_FILE, IMAGES_DIR, INSTANCE_DIR,
                                        RECORDER_FILE, SCENE_META_FILE)
from ptw_risk.raw_import.config_schema import RawImportConfig
from ptw_risk.raw_import.nucarla_actors import convert_frame
from ptw_risk.raw_import.nucarla_events import convert_collision, convert_event, first_collision_frame
from ptw_risk.raw_import.nucarla_meta import build_scene_meta

log = get_logger(__name__)

SOURCE_SCENES_DIR = "scenes"
SOURCE_MAPS_DIR = "maps"
SOURCE_META = "meta.json"
SOURCE_FRAMES = "frames.jsonl"
SOURCE_EVENTS = "events.json"
SOURCE_RECORDER = "carla_recorder.log"
RAW_MAPS_DIR = "maps"   # export reads <raw_root>/maps/<town>.xodr (configs/dataset/export.yaml xodr_dir_name)
XODR_SUFFIX = ".xodr"


def replace_symlink(link: Path, target: Path) -> None:
    """Point `link` at `target`, replacing an existing link (re-runs are idempotent)."""
    if not target.exists():
        raise FileNotFoundError(f"symlink target missing: {target}")
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        link.unlink()
    os.symlink(target, link)


def link_scene_files(src: Path, out: Path, cfg: RawImportConfig) -> None:
    """Symlink every face's RGB and instance folders and the recorder log."""
    for face, folder in cfg.face_folders.items():
        camera = src / cfg.source_rig / folder
        replace_symlink(out / IMAGES_DIR / f"CUBE_{face}", camera / cfg.rgb_subdir)
        replace_symlink(out / INSTANCE_DIR / f"CUBE_{face}", camera / cfg.inst_subdir)
    if (src / SOURCE_RECORDER).exists():
        replace_symlink(out / RECORDER_FILE, src / SOURCE_RECORDER)


def import_scene(src: Path, raw_root: Path, cfg: RawImportConfig) -> dict:
    """
    Import one nucarla scene folder.

    Args:
        src:      nucarla scene folder (<source_root>/scenes/<scene>).
        raw_root: output raw root.
        cfg:      import config.

    Returns:
        The written scene_meta dict.
    """
    meta = read_json(src / SOURCE_META)
    source_frames = read_jsonl(src / SOURCE_FRAMES)
    source_events = read_json(src / SOURCE_EVENTS)
    out = raw_root / meta["scene"]
    collisions = [convert_collision(c, int(source_frames[0]["frame"]), int(meta["ego_id"]))
                  for c in source_events["collisions"]]
    events = [convert_event(e, float(meta["fps"]), cfg.event_source) for e in source_events["events"]]
    scene_meta = build_scene_meta(meta, first_collision_frame(collisions), cfg)
    write_json(scene_meta, out / SCENE_META_FILE)
    write_jsonl((convert_frame(f, cfg) for f in source_frames), out / FRAMES_FILE)
    write_json(events, out / EVENTS_FILE)
    write_jsonl(collisions, out / COLLISIONS_FILE)
    link_scene_files(src, out, cfg)
    return scene_meta


def link_maps(source_root: Path, raw_root: Path, towns: set[str]) -> None:
    """Symlink the OpenDRIVE file of every town used by the imported scenes."""
    for town in sorted(towns):
        name = town + XODR_SUFFIX
        replace_symlink(raw_root / RAW_MAPS_DIR / name, source_root / SOURCE_MAPS_DIR / name)


def import_scenes(source_root: Path, raw_root: Path, scene_names: list[str], cfg: RawImportConfig) -> None:
    """
    Import the named nucarla scenes and the maps they need.

    Args:
        source_root: nucarla data folder holding scenes/ and maps/.
        raw_root:    output raw root (paths.raw_root).
        scene_names: scenes to import.
        cfg:         import config.
    """
    towns = set()
    for number, name in enumerate(scene_names, start=1):
        meta = import_scene(source_root / SOURCE_SCENES_DIR / name, raw_root, cfg)
        towns.add(meta["town"])
        log.info("imported %d/%d %s", number, len(scene_names), name)
    link_maps(source_root, raw_root, towns)
