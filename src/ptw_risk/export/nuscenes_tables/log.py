"""
log.py

`log` table (spec §6.2): one log per scene, with the generation conditions (town,
weather, time of day, traffic density, seed, scenario type, split).

Inputs : SceneContext
Outputs: list of log rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.export.nuscenes_tables.table_io import log_token
from ptw_risk.export.scene_context import SceneContext

VEHICLE_NAME = "carla_ptw"


def build_log_rows(ctx: SceneContext) -> list[dict]:
    """The single log row of a scene."""
    m = ctx.meta
    return [{"token": log_token(ctx.scene_name), "logfile": ctx.scene_name, "vehicle": VEHICLE_NAME,
             "date_captured": m.get("date_captured", ""), "location": m["town"],
             "town": m["town"], "weather": m["weather"], "time_of_day": m.get("time_of_day", ""),
             "traffic_density": m.get("traffic_density", ""), "seed": m["seed"],
             "scenario_type": m["scenario_type"], "split": ctx.split}]
