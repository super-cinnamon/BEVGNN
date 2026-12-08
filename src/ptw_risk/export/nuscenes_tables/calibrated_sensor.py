"""
calibrated_sensor.py

`calibrated_sensor` table (spec §6.2): per scene and channel, the actual mount (with
jitter) of each cube face. As in nuScenes, translation / rotation give the pose of the
*optical* frame (x right, y down, z forward) in the ego frame; the instance channel
shares the calibration of its RGB face.

Inputs : SceneContext (face calibrations)
Outputs: list of calibrated_sensor rows
Used by: export_dataset.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY
from ptw_risk.common.geometry.rotations import matrix_to_quaternion
from ptw_risk.export.channels import FaceCalibration
from ptw_risk.export.nuscenes_tables.sensor import instance_channel
from ptw_risk.export.nuscenes_tables.table_io import calibrated_sensor_token, sensor_token
from ptw_risk.export.scene_context import SceneContext


def optical_rotation_in_ego(calib: FaceCalibration) -> np.ndarray:
    """Rotation [3, 3] of the optical frame in the ego frame (R_ego_body @ R_body_optical)."""
    return calib.pose_ego_from_body[:3, :3] @ R_OPTICAL_FROM_BODY.T


def calibration_row(ctx: SceneContext, calib: FaceCalibration, channel: str) -> dict:
    """One calibrated_sensor row."""
    return {"token": calibrated_sensor_token(ctx.scene_name, channel), "sensor_token": sensor_token(channel),
            "translation": calib.pose_ego_from_body[:3, 3].tolist(),
            "rotation": matrix_to_quaternion(optical_rotation_in_ego(calib)).tolist(),
            "camera_intrinsic": calib.K.tolist(), "width": calib.width_px, "height": calib.height_px}


def build_calibrated_sensor_rows(ctx: SceneContext) -> list[dict]:
    """Calibrations of every RGB and instance channel of one scene."""
    rows = []
    for calib in ctx.calibs:
        rows.append(calibration_row(ctx, calib, calib.channel))
        rows.append(calibration_row(ctx, calib, instance_channel(calib.channel)))
    return rows
