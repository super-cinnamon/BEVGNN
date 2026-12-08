"""
file_layout.py

Relative paths of every file of the exported dataset (spec §6.1). Only this module knows
the naming scheme.

Inputs : scene names, frames, channels, sample tokens
Outputs: paths relative to <data_root> (str) or absolute Paths
Used by: export/, audit/
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.io import ext_store
from ptw_risk.common.raw_format import frame_file_name

MANIFEST_FILE = "manifest.json"
SPLITS_FILE = "splits.json"
EXT_DIR = ext_store.EXT_DIR


def sample_file_rel(prefix: str, face: str, scene_name: str, frame: int, ext: str) -> str:
    """
    Relative path of a per-face sample file.

    Args:
        prefix: "CUBE" (RGB), "INST" (instance) or "EGO" (ego mask).
        face:   cube face letter (F, R, B, L, U, D).
        ext:    file suffix including the dot.

    Example:
        >>> sample_file_rel("CUBE", "F", "s01", 3, ".jpg")
        'samples/CUBE_F/s01__CUBE_F__000003.jpg'
    """
    channel = f"{prefix}_{face}"
    return f"samples/{channel}/{scene_name}__{channel}__{frame_file_name(frame, ext)}"


def bev_file_rel(sample_tok: str) -> str:
    """Relative path of a BEV class raster."""
    return f"maps/bev/{sample_tok}.png"


def bev_valid_file_rel(sample_tok: str) -> str:
    """Relative path of a BEV validity raster."""
    return f"maps/bev_valid/{sample_tok}.png"


def mot_file_rel(scene_name: str) -> str:
    """Relative path of the ground-truth MOT file of a scene."""
    return f"tracks/gt/equirect/{scene_name}.txt"


def log_file_rel(scene_name: str) -> str:
    """Relative path of the kept CARLA recorder log."""
    return f"logs/{scene_name}.log"


def ext_table_path(data_root: Path, table: str, scene_name: str) -> Path:
    """Absolute path of one scene's partition of an extension table (common/io/ext_store.py)."""
    return ext_store.ext_table_path(data_root, table, scene_name)


def ext_table_dir(data_root: Path, table: str) -> Path:
    """Folder holding all partitions of an extension table (common/io/ext_store.py)."""
    return ext_store.ext_table_dir(data_root, table)


def face_of_channel(channel: str) -> str:
    """Face letter of a channel name, e.g. 'CUBE_L' -> 'L'."""
    return channel.split("_", 1)[1]
