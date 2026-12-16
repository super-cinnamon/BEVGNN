"""
frame_agents.py

`FrameAgents`: every agent of one sample (ego + kept detections) with the quantities the
graph needs, in the level ego frame of a given sample (spec §4). Also re-expresses a
frame's agents in another sample's ego frame, so that history (history.py) and track
velocities share one frame.

Inputs : per-agent arrays (ego frame, metres, m/s, radians) and the ego pose
Outputs: FrameAgents, re-expressed FrameAgents
Used by: agents_from_queries.py, track_velocity.py, history.py, build_graph.py
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ptw_risk.common.geometry.frames import invert_pose
from ptw_risk.common.geometry.rotations import wrap_angle


@dataclass
class FrameAgents:
    """
    Agents of one sample. Row 0 is always the ego (ego_node.py).

    Attributes (N agents):
        sample_token:         sample of these agents.
        pose_global_from_ego: [4, 4] level pose of the frame the arrays are expressed in.
        track_id:    [N] int; -1 untracked detection; features.ego_track_id for the ego.
        pos_m:       [N, 2] centre (x, y), metres.
        vel_mps:     [N, 2] velocity, m/s (absolute, i.e. not relative to the ego).
        yaw_rad:     [N] heading, radians.
        size_wl_m:   [N, 2] (width, length), metres.
        query:       [N, D] query vectors (zeros for the ego).
        class_probs: [N, C] fine-class probabilities (zeros for the ego).
        conf:        [N] detection confidence (1 for the ego).
        map_probs:   [N, M] map-class probabilities under the agent.
        has_history: [N] bool, velocity comes from a track (track_velocity.py).
        is_ego:      [N] bool.
        gt_token:    [N] object, matched ground-truth instance token or "" (label transfer only).
        road_id:     [N] int, lane_id: [N] int, lane_known: [N] bool (lane_relation.py).
        ego_dyn:     [N, 6] normalised rider signals (ego row; zeros for detections), or None.
        llm_feat:    [N, K] pooled language-model features (zeros for the ego), or None.
    """

    sample_token: str
    pose_global_from_ego: np.ndarray
    track_id: np.ndarray
    pos_m: np.ndarray
    vel_mps: np.ndarray
    yaw_rad: np.ndarray
    size_wl_m: np.ndarray
    query: np.ndarray
    class_probs: np.ndarray
    conf: np.ndarray
    map_probs: np.ndarray
    has_history: np.ndarray
    is_ego: np.ndarray
    gt_token: np.ndarray
    road_id: np.ndarray
    lane_id: np.ndarray
    lane_known: np.ndarray
    ego_dyn: np.ndarray | None = None
    llm_feat: np.ndarray | None = None

    @property
    def num_agents(self) -> int:
        """Number of agents N (ego included)."""
        return len(self.track_id)


def relative_se2(pose_from: np.ndarray, pose_to: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    2D transform taking points of the `pose_from` ego frame into the `pose_to` ego frame.

    Both poses are level (yaw only), so the transform is a 2D rotation + translation.

    Args:
        pose_from, pose_to: [4, 4] global-from-ego poses.

    Returns:
        rot: [2, 2], trans_m: [2], dyaw_rad: float, with p_to = rot @ p_from + trans_m.
    """
    rel = invert_pose(pose_to) @ pose_from
    rot = rel[:2, :2]
    return rot, rel[:2, 3], float(np.arctan2(rot[1, 0], rot[0, 0]))


def reexpress(agents: FrameAgents, pose_to: np.ndarray) -> FrameAgents:
    """
    The same agents expressed in another level ego frame.

    Args:
        agents:  agents in their own sample's ego frame.
        pose_to: [4, 4] global-from-ego pose of the target frame.

    Returns:
        Copy of `agents` with pos, vel, yaw and pose_global_from_ego changed.
    """
    rot, trans_m, dyaw_rad = relative_se2(agents.pose_global_from_ego, pose_to)
    return replace(
        agents,
        pose_global_from_ego=pose_to,
        pos_m=agents.pos_m @ rot.T + trans_m,
        vel_mps=agents.vel_mps @ rot.T,
        yaw_rad=wrap_angle(agents.yaw_rad + dyaw_rad),
    )


def select_agents(agents: FrameAgents, keep: np.ndarray) -> FrameAgents:
    """Copy of `agents` keeping rows where the [N] bool mask `keep` is True."""
    per_agent = {name: getattr(agents, name)[keep] for name in (
        "track_id", "pos_m", "vel_mps", "yaw_rad", "size_wl_m", "query", "class_probs", "conf",
        "map_probs", "has_history", "is_ego", "gt_token", "road_id", "lane_id", "lane_known")}
    for name in ("ego_dyn", "llm_feat"):
        if getattr(agents, name) is not None:
            per_agent[name] = getattr(agents, name)[keep]
    return replace(agents, **per_agent)
