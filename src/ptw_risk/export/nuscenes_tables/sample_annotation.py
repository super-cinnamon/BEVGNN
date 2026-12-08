"""
sample_annotation.py

`sample_annotation` table (spec §6.2): 3D box (centre, size w-l-h, yaw quaternion),
velocity, acceleration, yaw rate, attributes and visible pixels of every agent within
`annotation_max_range_m` of the ego. **The ego is excluded** (spec §19).

Inputs : SceneContext (agent_state, poses, visibility, roles), export config
Outputs: list of annotation rows (prev / next linked per instance)
Used by: export_dataset.py, instance.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.rotations import yaw_to_quaternion
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.nuscenes_tables.attribute import attribute_names
from ptw_risk.export.nuscenes_tables.table_io import annotation_token, attribute_token, link_prev_next
from ptw_risk.export.scene_context import SceneContext

NO_VISIBILITY_TOKEN = ""


def visible_pixels(ctx: SceneContext) -> dict[tuple[str, str], int]:
    """(sample_token, instance_token) -> visible pixels summed over faces."""
    if ctx.visibility is None or ctx.visibility.empty:
        return {}
    return ctx.visibility.groupby(["sample_token", "instance_token"])["visible_px"].sum().to_dict()


def annotated_agents(ctx: SceneContext, max_range_m: float) -> pd.DataFrame:
    """Non-ego agent rows within range of the ego, sorted by instance then time."""
    agents = ctx.agent_state[~ctx.agent_state["is_ego"]]
    ego_xy = {tok: pose[:2, 3] for tok, pose in zip(ctx.sample_toks, ctx.poses)}
    origin = np.stack([ego_xy[t] for t in agents["sample_token"]]) if len(agents) else np.zeros((0, 2))
    dist = np.hypot(agents["x_m"].to_numpy() - origin[:, 0], agents["y_m"].to_numpy() - origin[:, 1])
    return agents[dist <= max_range_m].sort_values(["instance_token", "t_us"])


def annotation_row(ctx: SceneContext, row, vis_px: int, cfg: ExportConfig) -> dict:
    """One annotation row from an agent_state row tuple."""
    speed = float(np.hypot(row.vx_mps, row.vy_mps))
    attrs = attribute_names(row.category, speed, ctx.roles.get(row.actor_id, ""), cfg)
    return {"token": annotation_token(ctx.scene_name, row.frame, row.actor_id), "sample_token": row.sample_token,
            "instance_token": row.instance_token, "attribute_tokens": [attribute_token(a) for a in attrs],
            "visibility_token": NO_VISIBILITY_TOKEN, "translation": [row.x_m, row.y_m, row.z_m],
            "size": [row.w_m, row.l_m, row.h_m], "rotation": yaw_to_quaternion(row.yaw_rad).tolist(),
            "yaw": row.yaw_rad, "velocity": [row.vx_mps, row.vy_mps], "acceleration": [row.ax_mps2, row.ay_mps2],
            "yaw_rate": row.yaw_rate_rps, "visible_px": vis_px, "category_name": row.category,
            "num_lidar_pts": 0, "num_radar_pts": 0}


def build_sample_annotation_rows(ctx: SceneContext, cfg: ExportConfig) -> list[dict]:
    """Annotation rows of one scene (ego excluded)."""
    vis = visible_pixels(ctx)
    rows = []
    for _, track in annotated_agents(ctx, cfg.annotation_max_range_m).groupby("instance_token", sort=False):
        track_rows = [annotation_row(ctx, r, int(vis.get((r.sample_token, r.instance_token), 0)), cfg)
                      for r in track.itertuples(index=False)]
        link_prev_next(track_rows)
        rows += track_rows
    return rows
