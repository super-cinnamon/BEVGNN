"""
scene.py

`scene` table (spec §6.2): one row per scene with first / last sample tokens and the
generation conditions.

Inputs : SceneContext
Outputs: list of scene rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.export.nuscenes_tables.table_io import log_token
from ptw_risk.export.scene_context import SceneContext


def build_scene_rows(ctx: SceneContext) -> list[dict]:
    """The single scene row."""
    m = ctx.meta
    return [{"token": ctx.scene_tok, "log_token": log_token(ctx.scene_name), "nbr_samples": len(ctx.sample_toks),
             "first_sample_token": ctx.sample_toks[0], "last_sample_token": ctx.sample_toks[-1],
             "name": ctx.scene_name, "description": m["scenario_type"],
             "town": m["town"], "weather": m["weather"], "time_of_day": m.get("time_of_day", ""),
             "traffic_density": m.get("traffic_density", ""), "seed": m["seed"],
             "scenario_type": m["scenario_type"], "split": ctx.split}]
