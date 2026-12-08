"""
channels.py

Cube-face calibrations and channel naming. Channels are named from the measured direction
of each face in the ego frame, not from the generator's labels: this is the spec §6.2 fix
(CAM_BACK_LEFT must point left, CAM_BACK_RIGHT right; here CUBE_L must point left).

Inputs : scene_meta rig and mount (CARLA convention), export config
Outputs: FaceCalibration per corrected channel
Used by: nuscenes_tables/calibrated_sensor.py, export_scene.py, visibility.py, ego_masks.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ptw_risk.common.geometry.carla_frames import carla_rotation_to_rh
from ptw_risk.common.geometry.equirect import direction_to_lonlat, lonlat_to_direction
from ptw_risk.common.geometry.frames import make_pose
from ptw_risk.common.geometry.pinhole import intrinsics_from_fov
from ptw_risk.common.geometry.rotations import ypr_to_matrix
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.ego_frame import rig_pose_in_ego

log = get_logger(__name__)


@dataclass
class FaceCalibration:
    """Calibration of one cube face."""

    raw_face: str                   # face key in the raw folder (images/CUBE_<raw_face>)
    channel: str                    # corrected channel name, e.g. "CUBE_L"
    pose_ego_from_body: np.ndarray  # [4, 4] camera body frame (x fwd, y left, z up) in ego
    K: np.ndarray                   # [3, 3] intrinsics
    width_px: int
    height_px: int


def face_direction(pose_ego_from_body: np.ndarray) -> tuple[float, float]:
    """(yaw_rad, pitch_rad) of the optical axis (body x) in the ego frame."""
    lon, lat = direction_to_lonlat(pose_ego_from_body[:3, 0][None])
    return float(lon[0]), float(lat[0])


def name_channel(yaw_rad: float, pitch_rad: float, cfg: ExportConfig) -> str:
    """
    Channel whose expected direction is closest to the measured one.

    Args:
        yaw_rad, pitch_rad: measured face direction in the ego frame.
        cfg: export config (channel_directions, tolerance).

    Returns:
        Channel name; raises ValueError if no channel is within tolerance.
    """
    measured = lonlat_to_direction(np.array([yaw_rad]), np.array([pitch_rad]))[0]
    best, best_angle = None, np.inf
    for channel, (yaw_deg, pitch_deg) in cfg.channel_directions.items():
        expected = lonlat_to_direction(np.deg2rad([yaw_deg]), np.deg2rad([pitch_deg]))[0]
        angle = float(np.degrees(np.arccos(np.clip(measured @ expected, -1.0, 1.0))))
        if angle < best_angle:
            best, best_angle = channel, angle
    if best_angle > cfg.channel_match_tolerance_deg:
        raise ValueError(f"face direction ({np.degrees(yaw_rad):.1f}, {np.degrees(pitch_rad):.1f}) deg "
                         f"matches no channel within {cfg.channel_match_tolerance_deg} deg")
    return best


def face_pose_in_ego(rig_pose: np.ndarray, face_rot: dict[str, float]) -> np.ndarray:
    """Pose [4, 4] of one face body frame in the ego frame (rig pose @ face rotation)."""
    rot_rig_face = ypr_to_matrix(*carla_rotation_to_rh(face_rot["pitch"], face_rot["yaw"], face_rot["roll"]))
    return make_pose(rig_pose[:3, :3] @ rot_rig_face, rig_pose[:3, 3])


def face_calibrations(meta: dict[str, Any], cfg: ExportConfig) -> list[FaceCalibration]:
    """
    Calibrations of all cube faces of a scene, with corrected channel names.

    Args:
        meta: scene_meta.json content (keys `ego.mount`, `rig.faces`, `rig.face_size_px`).
        cfg:  export config.

    Returns:
        One FaceCalibration per face, in raw face order.
    """
    rig_pose = rig_pose_in_ego(meta["ego"]["mount"])
    size_px = int(meta["rig"]["face_size_px"])
    K = intrinsics_from_fov(size_px, size_px, np.deg2rad(cfg.face_fov_deg))
    calibs = []
    for raw_face, face_rot in meta["rig"]["faces"].items():
        pose = face_pose_in_ego(rig_pose, face_rot)
        channel = name_channel(*face_direction(pose), cfg)
        if channel != f"CUBE_{raw_face}":
            log.warning("scene %s: raw face %s points like %s; renamed", meta["scene_name"], raw_face, channel)
        calibs.append(FaceCalibration(raw_face, channel, pose, K, size_px, size_px))
    check_unique_channels(calibs)
    return calibs


def check_unique_channels(calibs: list[FaceCalibration]) -> None:
    """Fail when two faces map to the same channel (broken rig definition)."""
    names = [c.channel for c in calibs]
    if len(set(names)) != len(names):
        raise ValueError(f"cube faces map to duplicate channels: {names}")
