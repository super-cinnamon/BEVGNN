"""
cache_paths.py

File layout of the Stage 2 caches (spec §14), under the roots of configs/paths.yaml:

    <cache_root>/<format>/<model_ver>/<scene>.pt              perception (FrameQueries per sample)
    <cache_root>/tracks/<scene>.txt                           tracker output (MOT, equirect)
    <cache_root>/matching/<format>/<model_ver>/<scene>.pt     query <-> track / ground truth
    <graph_root>/<format>/<model_ver>/<rule>/<scene>.pt       list of PyG Data, one per sample

The tracker always runs on the equirect frames whatever the perception format (spec §11),
so its cache does not depend on the format.

Inputs : PathsConfig roots, format / model version / rule / scene names
Outputs: Paths
Used by: caching/, training/ (graph datasets)
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.io import ext_store


def perception_cache_path(cache_root: Path, fmt: str, model_ver: str, scene: str) -> Path:
    """Perception cache file of a scene."""
    return Path(cache_root) / fmt / model_ver / f"{scene}.pt"


def tracking_cache_path(cache_root: Path, scene: str) -> Path:
    """Tracker MOT file of a scene."""
    return Path(cache_root) / "tracks" / f"{scene}.txt"


def matching_cache_path(cache_root: Path, fmt: str, model_ver: str, scene: str) -> Path:
    """Matching cache file of a scene."""
    return Path(cache_root) / "matching" / fmt / model_ver / f"{scene}.pt"


def graph_cache_path(graph_root: Path, fmt: str, model_ver: str, rule: str, scene: str) -> Path:
    """Graph cache file of a scene for one edge rule."""
    return Path(graph_root) / fmt / model_ver / rule / f"{scene}.pt"


def ext_table_path(data_root: Path, table: str, scene: str) -> Path:
    """One scene's partition of an extension table (common/io/ext_store.py)."""
    return ext_store.ext_table_path(data_root, table, scene)
