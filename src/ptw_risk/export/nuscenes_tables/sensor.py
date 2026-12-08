"""
sensor.py

`sensor` table (spec §6.2): one row per channel: cube RGB faces (CUBE_*) and cube
instance-segmentation faces (INST_*).

Inputs : channel names
Outputs: list of sensor rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.export.nuscenes_tables.table_io import sensor_token

MODALITY = "camera"


def instance_channel(rgb_channel: str) -> str:
    """Instance channel of an RGB channel, e.g. CUBE_F -> INST_F."""
    return "INST_" + rgb_channel.split("_", 1)[1]


def build_sensor_rows(rgb_channels: list[str]) -> list[dict]:
    """Sensor rows for RGB and instance channels."""
    channels = list(rgb_channels) + [instance_channel(c) for c in rgb_channels]
    return [{"token": sensor_token(c), "channel": c, "modality": MODALITY} for c in channels]
