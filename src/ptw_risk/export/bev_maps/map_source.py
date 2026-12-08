"""
map_source.py

Finds and loads the OpenDRIVE map of a scene, caching parsed layers per town: the scene's
own `<scene>/map.xodr` if present, else `<raw_root>/<xodr_dir_name>/<town>.xodr`.

Inputs : raw scene folder, town name, export config
Outputs: MapLayers or None (no map: BEV rasters and lane table degrade gracefully)
Used by: export_scene.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.export.bev_maps.map_layers import MapLayers, build_map_layers
from ptw_risk.export.bev_maps.xodr_parse import parse_xodr
from ptw_risk.export.config_schema import ExportConfig

log = get_logger(__name__)

_LAYER_CACHE: dict[Path, MapLayers] = {}


def find_xodr(scene_dir: Path, town: str, cfg: ExportConfig) -> Path | None:
    """Path of the scene's OpenDRIVE file, or None."""
    candidates = [Path(scene_dir) / cfg.xodr_scene_file, Path(scene_dir).parent / cfg.xodr_dir_name / f"{town}.xodr"]
    return next((p for p in candidates if p.exists()), None)


def load_map_layers(scene_dir: Path, town: str, cfg: ExportConfig) -> MapLayers | None:
    """Parsed map layers of a scene (cached by file), or None with a warning."""
    path = find_xodr(scene_dir, town, cfg)
    if path is None:
        log.warning("no OpenDRIVE map for %s (town %s): BEV maps and lanes skipped", scene_dir.name, town)
        return None
    if path not in _LAYER_CACHE:
        _LAYER_CACHE[path] = build_map_layers(parse_xodr(path), cfg.bev)
    return _LAYER_CACHE[path]
