"""
sample.py

`sample` table (spec §6.2): every 10 Hz sample, `is_keyframe` on every 5th (2 Hz).

Inputs : SceneContext, keyframe period
Outputs: list of sample rows (prev / next linked)
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.export.nuscenes_tables.table_io import link_prev_next
from ptw_risk.export.scene_context import SceneContext


def build_sample_rows(ctx: SceneContext, keyframe_every: int) -> list[dict]:
    """Sample rows of one scene, in time order."""
    rows = [{"token": tok, "timestamp": t_us, "scene_token": ctx.scene_tok, "frame": int(frame["frame"]),
             "is_keyframe": ctx.keyframe(i, keyframe_every)}
            for i, (tok, t_us, frame) in enumerate(zip(ctx.sample_toks, ctx.t_us, ctx.frames))]
    link_prev_next(rows)
    return rows
