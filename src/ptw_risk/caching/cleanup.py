"""
cleanup.py

Optional storage step (spec §20): once a scene is cached, delete its rendered images
(raw sub-folders from caching.yaml: cleanup_dirs) unless the scene is in the kept set
(perception set and test split). Recorder logs are always kept so scenes can be
re-rendered. Dry-run by default.

Inputs : raw root, scene names, kept scene names, CachingConfig
Outputs: list of deleted (or would-be-deleted) folders
Used by: scripts/build_cache.py (via stage2.py)
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def scenes_to_clean(scene_names: list[str], keep: set[str]) -> list[str]:
    """Scenes whose images may be deleted (not in the kept set), sorted."""
    return sorted(set(scene_names) - set(keep))


def image_dirs(raw_root: Path, scene: str, dirs: list[str]) -> list[Path]:
    """Existing image sub-folders of a raw scene."""
    return [Path(raw_root) / scene / d for d in dirs if (Path(raw_root) / scene / d).is_dir()]


def cleanup_images(raw_root: Path, scenes: list[str], dirs: list[str], dry_run: bool) -> list[Path]:
    """
    Delete image folders of the given scenes.

    Args:
        raw_root: paths.yaml: raw_root.
        scenes:   scenes to clean (scenes_to_clean).
        dirs:     sub-folder names to delete (caching.yaml: cleanup_dirs).
        dry_run:  only log.

    Returns:
        Folders deleted (or that would be deleted).
    """
    targets = [p for scene in scenes for p in image_dirs(raw_root, scene, dirs)]
    for path in targets:
        log.info("%s %s", "would delete" if dry_run else "deleting", path)
        if not dry_run:
            shutil.rmtree(path)
    return targets
