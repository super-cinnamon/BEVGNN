"""
sample_data.py

`sample_data` table (spec §6.2): one row per sensor (RGB and instance channel) per sample
whose file exists, linked prev / next per channel.

Inputs : SceneContext (files, calibrations), keyframe period
Outputs: list of sample_data rows
Used by: export_dataset.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.tokens import sample_data_token
from ptw_risk.export.nuscenes_tables.sensor import instance_channel
from ptw_risk.export.nuscenes_tables.table_io import calibrated_sensor_token, ego_pose_token, link_prev_next
from ptw_risk.export.scene_context import SceneContext


def data_row(ctx: SceneContext, index: int, channel: str, rel: str, size: tuple[int, int], key: bool) -> dict:
    """One sample_data row for file `rel` of `channel` at sample `index`."""
    frame = int(ctx.frames[index]["frame"])
    return {"token": sample_data_token(ctx.scene_name, frame, channel), "sample_token": ctx.sample_toks[index],
            "ego_pose_token": ego_pose_token(ctx.scene_name, frame),
            "calibrated_sensor_token": calibrated_sensor_token(ctx.scene_name, channel),
            "timestamp": ctx.t_us[index], "fileformat": Path(rel).suffix.lstrip("."), "is_key_frame": key,
            "width": size[0], "height": size[1], "filename": rel, "channel": channel}


def channel_rows(ctx: SceneContext, channel: str, size: tuple[int, int], keyframe_every: int) -> list[dict]:
    """Time-ordered rows of one channel (samples without a file are skipped)."""
    rows = []
    for i, frame in enumerate(ctx.frames):
        rel = ctx.files.get((int(frame["frame"]), channel))
        if rel is not None:
            rows.append(data_row(ctx, i, channel, rel, size, ctx.keyframe(i, keyframe_every)))
    link_prev_next(rows)
    return rows


def build_sample_data_rows(ctx: SceneContext, keyframe_every: int) -> list[dict]:
    """sample_data rows of every RGB and instance channel of a scene."""
    rows = []
    for calib in ctx.calibs:
        size = (calib.width_px, calib.height_px)
        for channel in (calib.channel, instance_channel(calib.channel)):
            rows += channel_rows(ctx, channel, size, keyframe_every)
    return rows
