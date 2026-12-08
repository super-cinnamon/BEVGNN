"""
pair_label.py

Writes the `pair_label` extension table (spec §6.3). The labels are computed by
labels/pair_future.py and labels/risk_levels.py; this module only checks columns and writes.

Inputs : PAIR_LABEL_COLUMNS DataFrame from labels/
Outputs: ext/pair_label/<scene>.parquet
Used by: labels/ pipeline (scripts/derive_labels.py)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.schemas import PAIR_LABEL_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "pair_label"


def write_pair_labels(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/pair_label/<scene>.parquet."""
    return write_ext_table(df, PAIR_LABEL_COLUMNS, data_root, TABLE, scene_name)
