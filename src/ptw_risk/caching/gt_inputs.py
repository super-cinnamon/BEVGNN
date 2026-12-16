"""
gt_inputs.py

Prepares the per-sample ground-truth and ego inputs Stage 2 needs, from the dataset tables
(agent_state, ego_state, lane, pair_label, action; columns in common/schemas.py):
ego poses and EgoInputs, ground-truth centres in the ego frame (for query_gt_match), lane
lookups and SampleLabels. Ego rows are never ground-truth targets (spec §19).

Inputs : DataFrames of ONE scene, sample tokens in time order
Outputs: per-sample dicts / lists aligned with the sample order
Used by: caching/stage2.py, caching/run_matching_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.frames import global_to_ego, level_ego_pose
from ptw_risk.graphs.ego_node import EGO_DYNAMICS_COLUMNS, EgoInputs
from ptw_risk.graphs.label_transfer import SampleLabels


@dataclass
class GtSample:
    """Non-ego ground-truth instances of one sample: tokens [G] and BEV centres [G, 2] (ego frame, m)."""

    tokens: np.ndarray
    xy_m: np.ndarray


def ego_pose_of(ego_row: pd.Series) -> np.ndarray:
    """Level global-from-ego pose [4, 4] of an ego_state row."""
    return level_ego_pose(ego_row["x_m"], ego_row["y_m"], ego_row["z_m"], ego_row["yaw_rad"])


def ego_inputs(sample_tokens: list[str], ego_state: pd.DataFrame, agent_state: pd.DataFrame,
               lanes: dict[str, dict[str, tuple[int, int]]]) -> list[EgoInputs]:
    """
    EgoInputs per sample (pose and speed from ego_state, size from the ego agent_state row).

    Args:
        sample_tokens: samples in time order.
        ego_state:     ego_state rows of the scene.
        agent_state:   agent_state rows of the scene.
        lanes:         sample -> instance token -> (road_id, lane_id), see lane_lookup.

    Returns:
        List aligned with sample_tokens.
    """
    ego_by_sample = ego_state.set_index("sample_token")
    ego_agents = agent_state[agent_state["is_ego"].astype(bool)].drop_duplicates("sample_token").set_index("sample_token")
    out = []
    for token in sample_tokens:
        row, agent = ego_by_sample.loc[token], ego_agents.loc[token]
        lane = lanes.get(token, {}).get(agent["instance_token"], (None, None))
        dynamics = np.array([float(row[c]) if c in row.index else 0.0 for c in EGO_DYNAMICS_COLUMNS])
        out.append(EgoInputs(token, ego_pose_of(row), float(row["speed_mps"]),
                             np.array([agent["w_m"], agent["l_m"]], float), lane[0], lane[1], dynamics))
    return out


def gt_samples(agent_state: pd.DataFrame, egos: list[EgoInputs]) -> dict[str, GtSample]:
    """
    Non-ego ground-truth centres per sample, in that sample's ego frame.

    Returns:
        sample token -> GtSample.
    """
    others = agent_state[~agent_state["is_ego"].astype(bool)]
    by_sample = dict(tuple(others.groupby("sample_token")))
    out = {}
    for ego in egos:
        rows = by_sample.get(ego.sample_token, others.iloc[:0])
        xyz = rows[["x_m", "y_m", "z_m"]].to_numpy(float).reshape(-1, 3)
        out[ego.sample_token] = GtSample(rows["instance_token"].to_numpy(object),
                                         global_to_ego(ego.pose_global_from_ego, xyz)[:, :2])
    return out


def lane_lookup(lane: pd.DataFrame) -> dict[str, dict[str, tuple[int, int]]]:
    """sample token -> instance token -> (road_id, lane_id), from the `lane` table."""
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for row in lane.itertuples(index=False):
        out.setdefault(row.sample_token, {})[row.instance_token] = (int(row.road_id), int(row.lane_id))
    return out


def instance_index(agent_state: pd.DataFrame) -> dict[str, int]:
    """Scene-level integer index of every instance token (sorted, ego included)."""
    return {token: k for k, token in enumerate(sorted(agent_state["instance_token"].unique()))}


def sample_labels(sample_tokens: list[str], tables: dict[str, pd.DataFrame], n_actions: int) -> list[SampleLabels]:
    """
    SampleLabels per sample.

    Args:
        sample_tokens: samples in time order.
        tables:        {"agent_state", "pair_label", "action"} DataFrames of the scene.
        n_actions:     number of action classes.

    Returns:
        List aligned with sample_tokens.
    """
    agents = tables["agent_state"]
    ego_token = agents.loc[agents["is_ego"].astype(bool), "instance_token"].iloc[0]
    index = instance_index(agents)
    pairs = dict(tuple(tables["pair_label"].groupby("sample_token")))
    actions = dict(tuple(tables["action"].groupby("sample_token")))
    empty_pairs, empty_actions = tables["pair_label"].iloc[:0], tables["action"].iloc[:0]
    return [SampleLabels(pairs.get(t, empty_pairs), actions.get(t, empty_actions), ego_token, index, n_actions)
            for t in sample_tokens]
