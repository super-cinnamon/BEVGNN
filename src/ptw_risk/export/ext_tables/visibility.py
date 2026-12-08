"""
visibility.py (ext table writer)

Writes the `visibility` extension table (spec §6.3): instance x face visible pixels and
tight 2D boxes. The table is computed by export/visibility.py.

Inputs : VISIBILITY_COLUMNS DataFrame
Outputs: ext/visibility/<scene>.parquet
Used by: export_scene.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.schemas import VISIBILITY_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "visibility"


def write_visibility(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/visibility/<scene>.parquet."""
    return write_ext_table(df, VISIBILITY_COLUMNS, data_root, TABLE, scene_name)
