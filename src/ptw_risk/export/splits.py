"""
splits.py

Scene splits (spec §6.4, §16 Stage 5): either read from a fixed splits.json
(splits.yaml fixed_splits_file), or by rule: a scene is `test` when its town or its weather is
held out; the remaining scenes are shuffled with a fixed seed and `val_fraction` of them
become `val`, the rest `train`.

Inputs : scene metadata (name, town, weather), SplitsConfig
Outputs: scene name -> split; splits.json {train, val, test}
Used by: export_dataset.py, audit/splits.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ptw_risk.common.config import REPO_ROOT
from ptw_risk.common.dataset_config import SplitsConfig
from ptw_risk.common.io.json_io import read_json, write_json
from ptw_risk.export.file_layout import SPLITS_FILE

SPLIT_NAMES = ("train", "val", "test")


def is_held_out(meta: dict[str, Any], cfg: SplitsConfig) -> bool:
    """True when the scene's town or weather is held out for testing."""
    return meta["town"] in cfg.held_out_towns or meta["weather"] in cfg.held_out_weathers


def read_fixed_splits(path: str, scene_names: list[str]) -> dict[str, str]:
    """
    Scene -> split from a splits.json ({split: [scene names]}); every scene must be listed.

    Args:
        path:        splits.json path, absolute or relative to the repository root.
        scene_names: scenes being exported.

    Returns:
        scene name -> "train" | "val" | "test", for the exported scenes only.
    """
    file = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
    membership = {scene: split for split, names in read_json(file).items() for scene in names}
    missing = sorted(set(scene_names) - set(membership))
    if missing:
        raise ValueError(f"{len(missing)} scenes missing from {file}: {missing[:5]}")
    return {name: membership[name] for name in scene_names}


def assign_splits(metas: list[dict[str, Any]], cfg: SplitsConfig) -> dict[str, str]:
    """
    Split of every scene: from cfg.fixed_splits_file when set, else by rule.

    Args:
        metas: scene_meta dicts (need scene_name, town, weather).
        cfg:   split config.

    Returns:
        scene name -> "train" | "val" | "test".
    """
    if cfg.fixed_splits_file:
        return read_fixed_splits(cfg.fixed_splits_file, [m["scene_name"] for m in metas])
    splits = {m["scene_name"]: "test" for m in metas if is_held_out(m, cfg)}
    rest = sorted(m["scene_name"] for m in metas if not is_held_out(m, cfg))
    order = np.random.default_rng(cfg.seed).permutation(len(rest))
    n_val = int(round(cfg.val_fraction * len(rest)))
    for rank, index in enumerate(order):
        splits[rest[index]] = "val" if rank < n_val else "train"
    return splits


def write_splits(splits: dict[str, str], data_root: Path) -> Path:
    """Write splits.json as {split: sorted scene names}."""
    content = {name: sorted(s for s, v in splits.items() if v == name) for name in SPLIT_NAMES}
    path = Path(data_root) / SPLITS_FILE
    write_json(content, path)
    return path
