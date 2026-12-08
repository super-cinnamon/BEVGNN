"""
action.py

Writes the `action` extension table (spec §6.3). The labels are computed by
labels/actions.py (scripts/derive_labels.py); this module only checks columns and writes.

Inputs : ACTION_COLUMNS DataFrame from labels/
Outputs: ext/action/<scene>.parquet
Used by: labels/ pipeline (scripts/derive_labels.py)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.schemas import ACTION_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "action"


def write_actions(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/action/<scene>.parquet."""
    return write_ext_table(df, ACTION_COLUMNS, data_root, TABLE, scene_name)
