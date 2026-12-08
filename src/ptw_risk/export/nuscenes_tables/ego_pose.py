"""
ego_pose.py

`ego_pose` table (spec §6.2): global pose of the level ego frame per sample (ground point
below the 360 rig, yaw only; spec §4). Rotation as a quaternion (w, x, y, z).

Inputs : SceneContext
Outputs: list of ego_pose rows
Used by: export_dataset.py
"""
from __future__ import annotations

from ptw_risk.common.geometry.rotations import matrix_to_quaternion
from ptw_risk.export.nuscenes_tables.table_io import ego_pose_token
from ptw_risk.export.scene_context import SceneContext


def build_ego_pose_rows(ctx: SceneContext) -> list[dict]:
    """One ego pose per sample."""
    return [{"token": ego_pose_token(ctx.scene_name, int(frame["frame"])), "timestamp": t_us,
             "translation": pose[:3, 3].tolist(), "rotation": matrix_to_quaternion(pose[:3, :3]).tolist()}
            for frame, t_us, pose in zip(ctx.frames, ctx.t_us, ctx.poses)]
