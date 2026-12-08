"""
lane_arrays.py

Scatters the `lane` table (common.schemas.LANE_COLUMNS) of one scene into [T, N] arrays
aligned with SceneArrays. Missing entries are flagged by `known` = False (OpenDRIVE lane
ids are signed, so no id value can serve as an "unknown" sentinel).

Inputs : SceneArrays, lane table (or None)
Outputs: LaneArrays
Used by: labels/actions.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptw_risk.labels.scene_arrays import SceneArrays

@dataclass
class LaneArrays:
    """[T, N] lane information; entries where `known` is False are meaningless."""

    known: np.ndarray
    road_id: np.ndarray
    lane_id: np.ndarray
    lane_type: np.ndarray
    is_junction: np.ndarray


def empty_lane_arrays(shape: tuple[int, int]) -> LaneArrays:
    """All-unknown lane arrays of the given [T, N] shape."""
    return LaneArrays(np.zeros(shape, dtype=bool), np.zeros(shape, dtype=int), np.zeros(shape, dtype=int),
                      np.full(shape, "", dtype=object), np.zeros(shape, dtype=bool))


def build_lane_arrays(scene: SceneArrays, lane: pd.DataFrame | None) -> LaneArrays:
    """
    Lane arrays of one scene.

    Args:
        scene: scene arrays.
        lane:  lane table (any scenes; rows of other scenes are ignored) or None.

    Returns:
        LaneArrays aligned with `scene`.
    """
    out = empty_lane_arrays(scene.present.shape)
    if lane is None or lane.empty:
        return out
    t_idx = pd.Index(scene.sample_tokens).get_indexer(lane["sample_token"])
    n_idx = pd.Index(scene.instances).get_indexer(lane["instance_token"])
    keep = (t_idx >= 0) & (n_idx >= 0)
    rows, t_idx, n_idx = lane[keep], t_idx[keep], n_idx[keep]
    out.known[t_idx, n_idx] = True
    out.road_id[t_idx, n_idx] = rows["road_id"].to_numpy(dtype=int)
    out.lane_id[t_idx, n_idx] = rows["lane_id"].to_numpy(dtype=int)
    out.lane_type[t_idx, n_idx] = rows["lane_type"].astype(str).to_numpy()
    out.is_junction[t_idx, n_idx] = rows["is_junction"].to_numpy(dtype=bool)
    return out
