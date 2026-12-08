"""
parquet_io.py

Read and write the Parquet extension tables (spec §6.3) from / to pandas DataFrames.

Inputs : DataFrames, paths
Outputs: Parquet files / DataFrames
Used by: export/ext_tables/, labels/, graphs/, real_data/
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame to Parquet (pyarrow engine), creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False)


def read_table(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet table, optionally only some columns."""
    return pd.read_parquet(path, engine="pyarrow", columns=columns)
