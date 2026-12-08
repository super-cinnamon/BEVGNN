"""
ext_io.py

Shared writer / reader for the partitioned extension tables: checks the column list
before writing so that consumers can rely on common/schemas.py.

Inputs : DataFrame, expected columns, data root, table name, scene name
Outputs: <data_root>/ext/<table>/<scene>.parquet
Used by: every writer in ext_tables/, audit/
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.io.parquet_io import read_table, write_table
from ptw_risk.export.file_layout import ext_table_dir, ext_table_path


def check_columns(df: pd.DataFrame, columns: list[str], table: str) -> None:
    """Raise ValueError when `df` lacks any of `columns`."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"table {table}: missing columns {missing}")


def write_ext_table(df: pd.DataFrame, columns: list[str], data_root: Path, table: str, scene_name: str) -> Path:
    """
    Write one scene's partition of an extension table with exactly `columns`, in order.

    Returns:
        Path written.
    """
    check_columns(df, columns, table)
    path = ext_table_path(data_root, table, scene_name)
    write_table(df[columns].reset_index(drop=True), path)
    return path


def read_ext_table(data_root: Path, table: str) -> pd.DataFrame | None:
    """Concatenate all partitions of a table; None if the table does not exist."""
    files = sorted(ext_table_dir(data_root, table).glob("*.parquet"))
    if not files:
        return None
    return pd.concat([read_table(f) for f in files], ignore_index=True)
