"""
attribute.py

`attribute` table (spec §6.2) and the rule giving each annotation its attributes:
motion state (vehicle moving / stopped / parked, pedestrian moving / standing) and rider
state for cycles (with / without rider).

Door and detailed pedestrian states are not in the raw format yet.
VERIFY (spec §22): add them once generation/ logs door and walker states.

Inputs : attribute names (export.yaml), agent category, speed, raw role
Outputs: attribute rows; attribute names per annotation
Used by: export_dataset.py, sample_annotation.py
"""
from __future__ import annotations

from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.nuscenes_tables.table_io import attribute_token

PARKED_ROLE = "parked"
PEDESTRIAN = "pedestrian"


def build_attribute_rows(cfg: ExportConfig) -> list[dict]:
    """One row per configured attribute name."""
    return [{"token": attribute_token(name), "name": name, "description": ""} for name in cfg.attributes]


def motion_attribute(category: str, speed_mps: float, role: str, cfg: ExportConfig) -> str:
    """Motion attribute of one annotation."""
    moving = speed_mps >= cfg.motion.moving_speed_mps
    if category == PEDESTRIAN:
        return "pedestrian.moving" if moving else "pedestrian.standing"
    if role == PARKED_ROLE:
        return "vehicle.parked"
    return "vehicle.moving" if moving else "vehicle.stopped"


def attribute_names(category: str, speed_mps: float, role: str, cfg: ExportConfig) -> list[str]:
    """All attribute names of one annotation (only those listed in the config are kept)."""
    names = [motion_attribute(category, speed_mps, role, cfg)]
    if category in cfg.cycle_classes:
        names.append("cycle.without_rider" if role == PARKED_ROLE else "cycle.with_rider")
    return [n for n in names if n in cfg.attributes]
