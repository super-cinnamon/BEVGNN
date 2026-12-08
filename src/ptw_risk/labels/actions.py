"""
actions.py

TITAN-style action labels from trajectories and lanes (spec §7): moving, stopped, parked,
turning, lane change, crossing, filtering, overtaking. Each rule gives a [T, N] mask; the
label of an (instance, sample) is the first action of `action_priority` whose mask is True.
Thresholds in labels.yaml: action_rules.

Inputs : SceneArrays (global frame), LaneArrays, labels config
Outputs: DataFrame with common.schemas.ACTION_COLUMNS (ego rows included)
Used by: labels/derive.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.rotations import wrap_angle
from ptw_risk.labels.config_schema import ActionRules, LabelsConfig
from ptw_risk.labels.lane_arrays import LaneArrays
from ptw_risk.labels.scene_arrays import SceneArrays


def stopped_mask(scene: SceneArrays, rules: ActionRules) -> np.ndarray:
    """[T, N] speed below the stopped threshold."""
    return np.nan_to_num(scene.speed_mps(), nan=np.inf) < rules.stopped_speed_mps


def parked_mask(scene: SceneArrays, rules: ActionRules) -> np.ndarray:
    """[T, N] non-pedestrian that never exceeds the parked speed in the whole scene."""
    max_speed = np.nanmax(np.where(scene.present, scene.speed_mps(), 0.0), axis=0)  # [N]
    parked = (max_speed < rules.parked_max_scene_speed_mps) & ~np.isin(scene.category, rules.pedestrian_classes)
    return scene.present & parked[None, :]


def turning_mask(scene: SceneArrays, rules: ActionRules) -> np.ndarray:
    """[T, N] |yaw rate| above the turning threshold."""
    return np.abs(np.nan_to_num(scene.yaw_rate_rps)) > rules.turning_yaw_rate_rps


def crossing_mask(scene: SceneArrays, lanes: LaneArrays, rules: ActionRules) -> np.ndarray:
    """[T, N] pedestrian standing / walking on a lane of a crossing lane type (e.g. Driving)."""
    is_ped = np.isin(scene.category, rules.pedestrian_classes)[None, :]
    return is_ped & lanes.known & np.isin(lanes.lane_type, rules.crossing_lane_types)


def lane_change_mask(scene: SceneArrays, lanes: LaneArrays, rules: ActionRules) -> np.ndarray:
    """
    [T, N] lane id at t - w differs from lane id at t + w on the same road, outside junctions.

    w = lane_change_window_s, converted to samples with the median sample period.
    """
    n_t = len(scene.t_s)
    dt_s = float(np.median(np.diff(scene.t_s))) if n_t > 1 else 1.0
    w = max(1, int(round(rules.lane_change_window_s / dt_s)))
    before, after = np.clip(np.arange(n_t) - w, 0, n_t - 1), np.clip(np.arange(n_t) + w, 0, n_t - 1)
    known = lanes.known[before] & lanes.known[after]
    same_road = lanes.road_id[before] == lanes.road_id[after]
    no_junction = ~(lanes.is_junction[before] | lanes.is_junction[after])
    return known & same_road & no_junction & (lanes.lane_id[before] != lanes.lane_id[after])


def passing_geometry(scene: SceneArrays, t: int, rules: ActionRules) -> tuple[np.ndarray, np.ndarray]:
    """
    For sample t: |lateral offset| [N, N] of j seen from i, and a [N, N] bool "i is passing j".

    i passes j when both are present, they head the same way, j is alongside i
    (|longitudinal| below the threshold) and i is faster by the minimum speed difference.
    """
    xy, yaw, speed = np.nan_to_num(scene.xy_m[t]), np.nan_to_num(scene.yaw_rad[t]), np.nan_to_num(scene.speed_mps()[t])
    rel = xy[None, :, :] - xy[:, None, :]  # [N, N, 2] position of j relative to i
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    lon = rel[..., 0] * cos + rel[..., 1] * sin  # in i's heading frame (R(-yaw_i))
    lat = -rel[..., 0] * sin + rel[..., 1] * cos
    same_dir = np.abs(wrap_angle(yaw[None, :] - yaw[:, None])) < np.deg2rad(rules.same_direction_max_deg)
    faster = (speed[:, None] - speed[None, :]) >= rules.passing_min_speed_diff_mps
    both = scene.present[t][:, None] & scene.present[t][None, :]
    passing = both & same_dir & faster & (np.abs(lon) < rules.alongside_longitudinal_m)
    np.fill_diagonal(passing, False)
    return np.abs(lat), passing


def filtering_overtaking_masks(scene: SceneArrays, rules: ActionRules) -> tuple[np.ndarray, np.ndarray]:
    """
    [T, N] filtering (PTW passing a vehicle closely) and overtaking (anyone passing anyone).
    """
    filtering = np.zeros(scene.present.shape, dtype=bool)
    overtaking = np.zeros(scene.present.shape, dtype=bool)
    is_ptw = np.isin(scene.category, rules.ptw_classes)
    is_vehicle = np.isin(scene.category, rules.vehicle_classes)
    for t in range(len(scene.t_s)):
        lat_m, passing = passing_geometry(scene, t, rules)
        close = passing & (lat_m < rules.filtering_lateral_m) & is_vehicle[None, :]
        filtering[t] = is_ptw & close.any(axis=1)
        overtaking[t] = (passing & (lat_m < rules.overtaking_lateral_m)).any(axis=1)
    return filtering, overtaking


def action_masks(scene: SceneArrays, lanes: LaneArrays, rules: ActionRules) -> dict[str, np.ndarray]:
    """All rule masks [T, N], keyed by action name."""
    filtering, overtaking = filtering_overtaking_masks(scene, rules)
    return {
        "moving": scene.present.copy(),
        "stopped": stopped_mask(scene, rules),
        "parked": parked_mask(scene, rules),
        "turning": turning_mask(scene, rules),
        "lane_change": lane_change_mask(scene, lanes, rules),
        "crossing": crossing_mask(scene, lanes, rules),
        "filtering": filtering,
        "overtaking": overtaking,
    }


def resolve_priority(masks: dict[str, np.ndarray], priority: list[str]) -> np.ndarray:
    """
    [T, N] index into `priority` of the first True mask (len(priority) where none is True).
    """
    stacked = np.stack([masks[name] for name in priority] + [np.ones_like(masks[priority[0]])])
    return np.argmax(stacked, axis=0)


def compute_actions(scene: SceneArrays, lanes: LaneArrays, cfg: LabelsConfig) -> pd.DataFrame:
    """
    Action label of every present (instance, sample) of one scene.

    Returns:
        DataFrame with ACTION_COLUMNS; action_id indexes cfg.actions.
    """
    masks = action_masks(scene, lanes, cfg.action_rules)
    chosen = resolve_priority(masks, cfg.action_priority)  # [T, N]
    t_idx, n_idx = np.nonzero(scene.present)
    names = np.array(cfg.action_priority + ["moving"])[chosen[t_idx, n_idx]]
    return pd.DataFrame({
        "scene_token": scene.scene_token,
        "sample_token": scene.sample_tokens[t_idx],
        "instance_token": scene.instances[n_idx],
        "action": names,
        "action_id": [cfg.actions.index(name) for name in names],
    })
