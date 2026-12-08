"""
collisions.py

Collisions used by the pair labels (spec §7):
- agent-agent collisions: box footprints overlap (gap <= 0);
- ego collisions: events of the collision sensor (event table, event_type from config).

Inputs : gaps (metres); event table (common.schemas.EVENT_COLUMNS); pair label rows
Outputs: bool flags; pair rows with `collision` updated
Used by: labels/pair_future.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def overlap_collision(min_gap_m: np.ndarray) -> np.ndarray:
    """[P] bool: footprints touch or overlap (gap <= 0) at some time in the window."""
    return np.asarray(min_gap_m) <= 0.0


def sensor_collisions(events: pd.DataFrame | None, scene_token: str, event_type: str) -> pd.DataFrame:
    """
    Collision-sensor events of one scene as (t_s, instance_a, instance_b).

    Args:
        events:      event table or None.
        scene_token: scene to keep.
        event_type:  event_type of collision events (labels.yaml: collision_event_type).

    Returns:
        DataFrame [t_s, instance_a, instance_b]; events with fewer than 2 participants are skipped.
    """
    columns = ["t_s", "instance_a", "instance_b"]
    if events is None or events.empty:
        return pd.DataFrame(columns=columns)
    keep = events[(events["scene_token"] == scene_token) & (events["event_type"] == event_type)]
    rows = []
    for _, event in keep.iterrows():
        participants = str(event["participants"]).split(";")
        if len(participants) >= 2:
            rows.append((event["t_us"] / 1e6, participants[0], participants[1]))
    return pd.DataFrame(rows, columns=columns)


def mark_sensor_collisions(pairs: pd.DataFrame, collisions: pd.DataFrame, horizon_s: float) -> pd.DataFrame:
    """
    Set `collision` on pair rows whose two instances collide within [t, t + horizon].

    Args:
        pairs:      rows with sender_instance, receiver_instance, collision and `t_s`
                    (sample time, seconds).
        collisions: output of `sensor_collisions`.
        horizon_s:  label horizon, seconds.

    Returns:
        Copy of `pairs` with `collision` updated (either direction of the pair).
    """
    pairs = pairs.copy()
    for _, hit in collisions.iterrows():
        same_pair = ((pairs["sender_instance"] == hit["instance_a"]) & (pairs["receiver_instance"] == hit["instance_b"])) | (
            (pairs["sender_instance"] == hit["instance_b"]) & (pairs["receiver_instance"] == hit["instance_a"]))
        in_window = (pairs["t_s"] <= hit["t_s"]) & (hit["t_s"] <= pairs["t_s"] + horizon_s)
        pairs.loc[same_pair & in_window, "collision"] = True
    return pairs
