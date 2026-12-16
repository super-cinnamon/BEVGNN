"""
config_schema.py

Typed schema of configs/raw_import.yaml.

Inputs : configs/raw_import.yaml
Outputs: RawImportConfig dataclass
Used by: every module of raw_import/, scripts/import_nucarla.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class RawImportConfig:
    """configs/raw_import.yaml."""

    source_rig: str
    face_folders: dict[str, str]
    rgb_subdir: str
    inst_subdir: str
    role_map: dict[str, str]
    night_sun_altitude_deg: float
    event_source: str


def load_raw_import_config(path: str = "raw_import.yaml") -> RawImportConfig:
    """Load configs/raw_import.yaml."""
    return load_config(path, RawImportConfig)
