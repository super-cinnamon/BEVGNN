"""
dataset_config.py

Typed access to the dataset-wide configs used by several tasks:
configs/dataset/categories.yaml, bev_map.yaml, splits.yaml and the `actions` list of
labels.yaml (the rest of labels.yaml belongs to labels/config_schema.py).

Inputs : YAML files under configs/dataset/
Outputs: frozen dataclasses and small lookup helpers
Used by: export/, labels/, perception/, tracking/, graphs/, model/, evaluation/
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from ptw_risk.common.config import load_config, load_yaml


@dataclass(frozen=True)
class FineClass:
    """One fine class: our name, closest Qwen-Drive class, COCO id for the YOLO tracker."""

    name: str
    qwen_class: str
    coco_id: int


@dataclass(frozen=True)
class BlueprintRule:
    """CARLA blueprint pattern (fnmatch) -> fine class name."""

    pattern: str
    fine_class: str


@dataclass(frozen=True)
class CategoriesConfig:
    """configs/dataset/categories.yaml."""

    fine_classes: list[FineClass]
    motorcycle_classes: list[str]
    ego_yolo_classes: list[str]
    blueprint_rules: list[BlueprintRule]

    def names(self) -> list[str]:
        """Fine class names in index order."""
        return [c.name for c in self.fine_classes]

    def index_of(self, name: str) -> int:
        """Class index of a fine class name (raises KeyError if unknown)."""
        names = self.names()
        if name not in names:
            raise KeyError(f"unknown fine class {name!r}; known: {names}")
        return names.index(name)

    def coco_ids(self) -> list[int]:
        """COCO id per fine class, in index order."""
        return [c.coco_id for c in self.fine_classes]


@dataclass(frozen=True)
class BevMapConfig:
    """configs/dataset/bev_map.yaml (grid geometry: common/geometry/bev_grid.py)."""

    x_range_m: tuple[float, float]
    y_range_m: tuple[float, float]
    resolution_m: float
    classes: list[str]
    background_class: str


@dataclass(frozen=True)
class SplitsConfig:
    """configs/dataset/splits.yaml."""

    held_out_towns: list[str]
    held_out_weathers: list[str]
    val_fraction: float
    seed: int
    # Optional splits.json ({train, val, test}: scene names) that replaces the rule above;
    # absolute, or relative to the repository root.
    fixed_splits_file: str | None = None


def load_categories(path: str = "dataset/categories.yaml") -> CategoriesConfig:
    """Load and check the category config (every rule must name a known fine class)."""
    cfg = load_config(path, CategoriesConfig)
    unknown = {r.fine_class for r in cfg.blueprint_rules} - set(cfg.names())
    if unknown:
        raise ValueError(f"{path}: blueprint_rules use unknown fine classes {sorted(unknown)}")
    return cfg


def load_bev_map(path: str = "dataset/bev_map.yaml") -> BevMapConfig:
    """Load the BEV map raster config."""
    return load_config(path, BevMapConfig)


def load_splits(path: str = "dataset/splits.yaml") -> SplitsConfig:
    """Load the split config."""
    return load_config(path, SplitsConfig)


def load_action_names(path: str = "dataset/labels.yaml") -> list[str]:
    """Action class names in index order (the `actions` key of labels.yaml)."""
    return list(load_yaml(path)["actions"])


def fine_class_of_blueprint(blueprint_id: str, cfg: CategoriesConfig) -> str | None:
    """
    Fine class of a CARLA blueprint id, by the first matching rule.

    Args:
        blueprint_id: e.g. "vehicle.yamaha.yzf".
        cfg:          categories config.

    Returns:
        Fine class name, or None when no rule matches (e.g. sensors, props).
    """
    for rule in cfg.blueprint_rules:
        if fnmatch.fnmatch(blueprint_id, rule.pattern):
            return rule.fine_class
    return None
