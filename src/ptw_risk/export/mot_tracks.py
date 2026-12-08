"""
mot_tracks.py

Ground-truth MOT tracks on the equirectangular frame (spec §6.4): the 8 corners of every
agent box are moved into the 360 rig frame, projected onto the panorama
(common/geometry/equirect.py), and the tight 2D box is taken with the seam-aware span
(boxes crossing the seam have u2 > W). The ego is excluded. Track id = CARLA actor id;
frame = 1-based sample index; class = COCO id of the fine class.

Inputs : agent_state rows, global-from-ego poses, rig pose in ego, visibility table, config
Outputs: MOT DataFrame (common/io/mot_io.MOT_COLUMNS); tracks/gt/equirect/<scene>.txt
Used by: export_scene.py; consumed by evaluation/tracking.py
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ptw_risk.common.dataset_config import CategoriesConfig
from ptw_risk.common.geometry.boxes3d import box_corners
from ptw_risk.common.geometry.equirect import project_points_equirect, unwrap_u_span
from ptw_risk.common.geometry.frames import global_to_ego, invert_pose, transform_points
from ptw_risk.common.io.mot_io import MOT_COLUMNS
from ptw_risk.common.geometry.rotations import matrix_to_ypr
from ptw_risk.export.config_schema import MotConfig

GT_CONF = 1.0
NO_VIS = -1


def corners_in_rig(row: Any, pose_global_from_ego: np.ndarray, pose_ego_from_rig: np.ndarray) -> np.ndarray:
    """The 8 box corners [8, 3] of one agent (an agent_state row tuple) in the rig body frame, metres."""
    ego_yaw = matrix_to_ypr(pose_global_from_ego[:3, :3])[0]
    center_ego = global_to_ego(pose_global_from_ego, np.array([[row.x_m, row.y_m, row.z_m]]))[0]
    corners_ego = box_corners(center_ego, np.array([row.w_m, row.l_m, row.h_m]), row.yaw_rad - ego_yaw)
    return transform_points(invert_pose(pose_ego_from_rig), corners_ego)


def equirect_box(corners_rig: np.ndarray, cfg: MotConfig) -> np.ndarray | None:
    """
    Tight panorama box [x1, y1, x2, y2] (unwrapped) of box corners, or None when the box is
    wider than `max_box_width_frac` of the panorama (camera inside or touching the box).
    """
    uv, _ = project_points_equirect(corners_rig, cfg.width_px, cfg.height_px)
    u1, u2 = unwrap_u_span(uv[:, 0], cfg.width_px)
    if u2 - u1 > cfg.max_box_width_frac * cfg.width_px:
        return None
    return np.array([u1, uv[:, 1].min(), u2, uv[:, 1].max()])


def visible_enough(visibility: pd.DataFrame | None, min_px: int) -> set[tuple[str, str]] | None:
    """(sample_token, instance_token) pairs with at least `min_px` visible pixels; None = no filter."""
    if visibility is None or visibility.empty:
        return None
    total = visibility.groupby(["sample_token", "instance_token"])["visible_px"].sum()
    return set(total[total >= min_px].index)


def build_gt_tracks(agent_state: pd.DataFrame, poses: dict[str, np.ndarray], rig_pose: np.ndarray,
                    visibility: pd.DataFrame | None, categories: CategoriesConfig, cfg: MotConfig) -> pd.DataFrame:
    """
    Ground-truth MOT rows of one scene.

    Args:
        agent_state: AGENT_STATE_COLUMNS rows of the scene.
        poses:       sample token -> [4, 4] global-from-ego pose.
        rig_pose:    [4, 4] ego-from-rig pose.
        visibility:  VISIBILITY_COLUMNS table or None (then no visibility filter).
        categories:  for COCO ids.
        cfg:         MOT export config.

    Returns:
        DataFrame with MOT_COLUMNS.
    """
    frame_of = {tok: i + 1 for i, tok in enumerate(poses)}
    keep = visible_enough(visibility, cfg.min_visible_px)
    coco = dict(zip(categories.names(), categories.coco_ids()))
    rows = []
    for row in agent_state[~agent_state["is_ego"]].itertuples(index=False):
        pose = poses[row.sample_token]
        if np.hypot(row.x_m - pose[0, 3], row.y_m - pose[1, 3]) > cfg.max_range_m:
            continue
        if keep is not None and (row.sample_token, row.instance_token) not in keep:
            continue
        box = equirect_box(corners_in_rig(row, pose, rig_pose), cfg)
        if box is not None:
            rows.append([frame_of[row.sample_token], row.actor_id, box[0], box[1], box[2] - box[0], box[3] - box[1],
                         GT_CONF, coco.get(row.category, NO_VIS), NO_VIS, NO_VIS])
    return pd.DataFrame(rows, columns=MOT_COLUMNS)
