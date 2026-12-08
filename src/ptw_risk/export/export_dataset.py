"""
export_dataset.py

Top-level export (spec §6): assigns splits, exports every raw scene, then writes the
nuScenes JSON tables (v2.0/), the dataset-wide tables (sensor, category, attribute,
category_map), the manifest and splits.json.

Inputs : raw root, data root, configs
Outputs: the dataset under <data_root> (spec §6.1)
Used by: scripts/export.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.dataset_config import SplitsConfig
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.export.export_scene import ExportDeps, export_scene
from ptw_risk.export.ext_tables.category_map import build_category_map, write_category_map
from ptw_risk.export.manifest import build_manifest, write_manifest
from ptw_risk.export.nuscenes_tables.attribute import build_attribute_rows
from ptw_risk.export.nuscenes_tables.category import build_category_rows
from ptw_risk.export.nuscenes_tables.sensor import build_sensor_rows
from ptw_risk.export.nuscenes_tables.table_io import TABLE_NAMES, write_nuscenes_table
from ptw_risk.export.raw_reader import list_raw_scenes, read_scene_meta
from ptw_risk.export.splits import assign_splits, write_splits

log = get_logger(__name__)


def select_scenes(raw_root: Path, scene_names: list[str] | None) -> list[Path]:
    """Raw scene folders to export (all, or only the named ones)."""
    dirs = list_raw_scenes(raw_root)
    if scene_names:
        dirs = [d for d in dirs if d.name in set(scene_names)]
    if not dirs:
        raise FileNotFoundError(f"no raw scenes found under {raw_root}")
    return dirs


def global_rows(deps: ExportDeps) -> dict[str, list[dict]]:
    """Rows of the dataset-wide tables."""
    return {"sensor": build_sensor_rows(list(deps.cfg.channel_directions)),
            "category": build_category_rows(deps.categories), "attribute": build_attribute_rows(deps.cfg)}


def export_dataset(raw_root: Path, deps: ExportDeps, splits_cfg: SplitsConfig,
                   scene_names: list[str] | None = None) -> dict[str, list[dict]]:
    """
    Export all (or the named) raw scenes into the dataset.

    Args:
        raw_root:    folder of raw scenes (paths.raw_root).
        deps:        export configs and data root.
        splits_cfg:  split config.
        scene_names: optional subset of scene names.

    Returns:
        Table name -> all rows written (useful for tests and logging).
    """
    dirs = select_scenes(raw_root, scene_names)
    metas = [read_scene_meta(d) for d in dirs]
    splits = assign_splits(metas, splits_cfg)
    tables: dict[str, list[dict]] = {name: [] for name in TABLE_NAMES}
    for scene_dir, meta in zip(dirs, metas):
        for name, rows in export_scene(scene_dir, splits[meta["scene_name"]], deps).items():
            tables[name] += rows
    tables.update(global_rows(deps))
    for name, rows in tables.items():
        write_nuscenes_table(rows, deps.data_root, deps.cfg.version_dir, name)
    write_category_map(build_category_map(deps.categories), deps.data_root)
    write_manifest(build_manifest(metas, deps.cfg), deps.data_root)
    write_splits(splits, deps.data_root)
    log.info("exported %d scenes to %s", len(dirs), deps.data_root)
    return tables
