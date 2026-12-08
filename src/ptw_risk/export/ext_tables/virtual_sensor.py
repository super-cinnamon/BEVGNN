"""
virtual_sensor.py

Writes the `virtual_sensor` extension table (spec §6.3): per format and view, camera model,
yaw, pitch, FOV, size and view tag. Rows are built by formats/virtual_sensors.py.

Inputs : VIRTUAL_SENSOR_COLUMNS DataFrame
Outputs: ext/virtual_sensor/<format>.parquet (partitioned by format, not scene)
Used by: formats/ (scripts/make_formats.py)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.schemas import VIRTUAL_SENSOR_COLUMNS
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "virtual_sensor"


def write_virtual_sensors(df: pd.DataFrame, data_root: Path, format_name: str) -> Path:
    """Write ext/virtual_sensor/<format>.parquet."""
    return write_ext_table(df, VIRTUAL_SENSOR_COLUMNS, data_root, TABLE, format_name)
