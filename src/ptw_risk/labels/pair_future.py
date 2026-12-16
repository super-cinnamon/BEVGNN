"""
pair_future.py

Pair-future labels (spec §7): for every ordered pair (sender, receiver) whose centres are
within `pair_radius_m` at sample t, over [t, t + horizon]: minimum footprint gap, time of
that minimum, speed difference (sender minus receiver) at that time, collision, conflict
flag, risk level and time to conflict (ttc_s: first time the gap falls below the pair's
conflict gap). Gap thresholds depend on the agent types of the pair, and excluded type pairs
(pedestrian-pedestrian) are never risky (labels/pair_types.py).

The footprint gap is symmetric, so it is computed once per unordered pair and frame.

Inputs : SceneArrays of one scene (global frame), optional event table
Outputs: DataFrame with common.schemas.PAIR_LABEL_COLUMNS
Used by: labels/derive.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.schemas import PAIR_LABEL_COLUMNS
from ptw_risk.labels.box_gap import footprint_corners_batch, footprint_gaps_m
from ptw_risk.labels.collisions import (
    mark_sensor_collisions,
    overlap_collision,
    sensor_collisions,
)
from ptw_risk.labels.config_schema import LabelsConfig
from ptw_risk.labels.future_mask import future_complete, window_indices
from ptw_risk.labels.pair_types import pair_rules
from ptw_risk.labels.risk_levels import conflict_flag, risk_level
from ptw_risk.labels.scene_arrays import SceneArrays

log = get_logger(__name__)


def pairs_within_radius(xy_m: np.ndarray, present: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Ordered pairs (sender, receiver), sender != receiver, both present, centres within radius.

    Args:
        xy_m:     [N, 2] positions at one sample, metres.
        present:  [N] bool.
        radius_m: pair radius, metres.

    Returns:
        senders [P], receivers [P] (instance indices).
    """
    dist_m = np.linalg.norm(xy_m[:, None, :] - xy_m[None, :, :], axis=-1)  # [N, N]
    ok = present[:, None] & present[None, :] & (dist_m <= radius_m)
    np.fill_diagonal(ok, False)
    senders, receivers = np.nonzero(ok)
    return senders, receivers


def candidate_pairs(scene: SceneArrays, radius_m: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Ordered pairs within the radius at every sample: list of length T of (senders, receivers)."""
    xy = np.nan_to_num(scene.xy_m)
    return [pairs_within_radius(xy[t], scene.present[t], radius_m) for t in range(len(scene.t_s))]


def unordered_pair_index(pairs_per_t: list[tuple[np.ndarray, np.ndarray]], n_instances: int) -> np.ndarray:
    """
    Lookup [N, N] -> column of the gap table for each unordered pair seen at any sample (-1 otherwise).
    """
    lookup = np.full((n_instances, n_instances), -1, dtype=int)
    seen = sorted({(min(s, r), max(s, r)) for senders, receivers in pairs_per_t for s, r in zip(senders, receivers)})
    for column, (a, b) in enumerate(seen):
        lookup[a, b] = lookup[b, a] = column
    return lookup


def gap_table(scene: SceneArrays, lookup: np.ndarray) -> np.ndarray:
    """
    Footprint gap of every tracked unordered pair at every sample.

    Returns:
        [T, U] gaps, metres (NaN where either instance is absent).
    """
    a_idx, b_idx = np.nonzero(np.triu(lookup >= 0, k=1))
    columns = lookup[a_idx, b_idx]
    n_t, n_u = len(scene.t_s), len(columns)
    if n_u == 0:
        return np.zeros((n_t, 0))
    corners = footprint_corners_batch(scene.xy_m.reshape(-1, 2), np.tile(scene.width_m, n_t),
                                      np.tile(scene.length_m, n_t), scene.yaw_rad.reshape(-1))
    corners = corners.reshape(n_t, -1, 4, 2)  # [T, N, 4, 2]
    gaps = footprint_gaps_m(corners[:, a_idx].reshape(-1, 4, 2), corners[:, b_idx].reshape(-1, 4, 2))
    table = np.full((n_t, n_u), np.nan)
    table[:, columns] = gaps.reshape(n_t, n_u)
    return table


def time_to_conflict(gaps: np.ndarray, times_s: np.ndarray, conflict_gap_m: np.ndarray) -> np.ndarray:
    """
    [P] time of the first window sample whose gap is below the pair's conflict gap (NaN: none).

    Args:
        gaps:           [K, P] gaps over the window, metres (NaN when a member is absent).
        times_s:        [K] window times relative to the sample, seconds.
        conflict_gap_m: [P] thresholds.

    Example:
        >>> time_to_conflict(np.array([[3.0, 3.0], [0.5, 2.0]]), np.array([0.0, 0.5]), np.array([1.0, 1.0]))
        array([0.5, nan])
    """
    below = np.nan_to_num(gaps, nan=np.inf) < conflict_gap_m[None, :]
    first = np.argmax(below, axis=0)
    return np.where(below.any(axis=0), times_s[first], np.nan)


def sample_pair_rows(scene: SceneArrays, t: int, pairs: tuple[np.ndarray, np.ndarray],
                     gaps: np.ndarray, window: np.ndarray, conflict_gap_m: np.ndarray) -> pd.DataFrame:
    """
    Minimum gap, its time, the speed difference and the time to conflict for the pairs of one sample.

    Args:
        scene:  scene arrays.
        t:      sample index.
        pairs:  (senders [P], receivers [P]).
        gaps:   [K, P] gaps over the window, metres.
        window: [K] sample indices of the window.
        conflict_gap_m: [P] conflict gap of each pair (per agent-type pair).

    Returns:
        DataFrame with the pair columns that do not depend on thresholds.
    """
    senders, receivers = pairs
    k_min = np.nanargmin(gaps, axis=0)  # [P]; gaps[0] is finite because both are present at t
    frame_min = window[k_min]
    speed = scene.speed_mps()
    return pd.DataFrame({
        "scene_token": scene.scene_token,
        "sample_token": scene.sample_tokens[t],
        "sender_instance": scene.instances[senders],
        "receiver_instance": scene.instances[receivers],
        "min_gap_m": gaps[k_min, np.arange(len(senders))],
        "t_min_s": scene.t_s[frame_min] - scene.t_s[t],
        "dspeed_mps": speed[frame_min, senders] - speed[frame_min, receivers],
        "ttc_s": time_to_conflict(gaps, scene.t_s[window] - scene.t_s[t], conflict_gap_m),
        "t_s": scene.t_s[t],
    })


def raw_pair_rows(scene: SceneArrays, cfg: LabelsConfig) -> pd.DataFrame:
    """Threshold-free pair rows of every sample (plus `t_s` and `future_complete`)."""
    pairs_per_t = candidate_pairs(scene, cfg.pair_radius_m)
    lookup = unordered_pair_index(pairs_per_t, len(scene.instances))
    table = gap_table(scene, lookup)
    complete = future_complete(scene.t_s, cfg.horizon_s, cfg.time_tolerance_s)
    frames = []
    for t, (senders, receivers) in enumerate(pairs_per_t):
        if len(senders) == 0 or not (complete[t] or cfg.keep_incomplete_future):
            continue
        window = window_indices(scene.t_s, t, cfg.horizon_s, cfg.time_tolerance_s)
        gaps = table[window][:, lookup[senders, receivers]]  # [K, P]
        scale, excluded = pair_rules(scene.category, senders, receivers, cfg)
        rows = sample_pair_rows(scene, t, (senders, receivers), gaps, window, cfg.conflict_gap_m * scale)
        rows["future_complete"] = bool(complete[t])
        rows["gap_scale"], rows["excluded"] = scale, excluded
        frames.append(rows)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PAIR_LABEL_COLUMNS + ["t_s"])


def compute_pair_labels(scene: SceneArrays, cfg: LabelsConfig, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Pair labels of one scene.

    Args:
        scene:  scene arrays (global frame).
        cfg:    labels config.
        events: optional event table (collision-sensor events mark ego collisions).

    Returns:
        DataFrame with PAIR_LABEL_COLUMNS.
    """
    rows = raw_pair_rows(scene, cfg)
    if rows.empty:
        return rows[PAIR_LABEL_COLUMNS]
    rows["collision"] = overlap_collision(rows["min_gap_m"].to_numpy())
    hits = sensor_collisions(events, scene.scene_token, cfg.collision_event_type)
    rows = mark_sensor_collisions(rows, hits, cfg.horizon_s)
    gap, t_min, coll = rows["min_gap_m"].to_numpy(), rows["t_min_s"].to_numpy(), rows["collision"].to_numpy(bool)
    scale, excluded = rows["gap_scale"].to_numpy(float), rows["excluded"].to_numpy(bool)
    rows["y_conflict"] = conflict_flag(gap, coll, cfg.conflict_gap_m * scale) & ~excluded
    rows["risk_level"] = np.where(excluded, 0, risk_level(gap, t_min, coll, cfg, scale))
    # A sensor collision whose footprints never come that close still gets a time to conflict.
    rows["ttc_s"] = np.where(coll & np.isnan(rows["ttc_s"].to_numpy(float)), t_min, rows["ttc_s"])
    rows.loc[excluded, "ttc_s"] = np.nan
    log.debug("scene %s: %d pair rows, %d conflicts", scene.scene_token, len(rows), int(rows["y_conflict"].sum()))
    return rows[PAIR_LABEL_COLUMNS]
