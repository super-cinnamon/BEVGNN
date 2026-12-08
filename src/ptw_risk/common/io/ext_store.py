"""
ext_store.py

Location and access of the Parquet extension tables (spec §6.3). Every table is
partitioned by scene: <data_root>/ext/<table>/<scene_name>.parquet. This is the one
definition of that layout; export, labels, caching, audit and real_data all use it.

Inputs : data root, table name, scene name, DataFrames
Outputs: partition paths, concatenated DataFrames
Used by: export/, labels/run.py, caching/stage2.py, real_data/, audit/
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.io.parquet_io import read_table, write_table

EXT_DIR = "ext"


def ext_table_dir(data_root: str | Path, table: str) -> Path:
    """Folder holding all scene partitions of an extension table."""
    return Path(data_root) / EXT_DIR / table


def ext_table_path(data_root: str | Path, table: str, scene_name: str) -> Path:
    """Path of one scene's partition of an extension table."""
    return ext_table_dir(data_root, table) / f"{scene_name}.parquet"


def ext_table_scenes(data_root: str | Path, table: str) -> list[str]:
    """Scene names that have a partition of `table`, sorted."""
    return sorted(p.stem for p in ext_table_dir(data_root, table).glob("*.parquet"))


def write_ext_partition(df: pd.DataFrame, data_root: str | Path, table: str, scene_name: str) -> Path:
    """Write one scene's partition (index dropped); returns the path written."""
    path = ext_table_path(data_root, table, scene_name)
    write_table(df.reset_index(drop=True), path)
    return path


def read_ext_partition(data_root: str | Path, table: str, scene_name: str) -> pd.DataFrame | None:
    """Read one scene's partition, or None when it does not exist."""
    path = ext_table_path(data_root, table, scene_name)
    return read_table(path) if path.exists() else None


def read_ext_table(data_root: str | Path, table: str, scenes: list[str] | None = None) -> pd.DataFrame | None:
    """
    Concatenate the partitions of a table.

    Args:
        data_root: dataset root.
        table:     table name, e.g. "agent_state".
        scenes:    restrict to these scene names (None = all partitions).

    Returns:
        DataFrame, or None when no partition exists.
    """
    names = ext_table_scenes(data_root, table) if scenes is None else scenes
    parts = [df for df in (read_ext_partition(data_root, table, s) for s in names) if df is not None]
    return pd.concat(parts, ignore_index=True) if parts else None
