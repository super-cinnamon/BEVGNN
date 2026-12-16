"""
nucarla_events.py

Converts nucarla events.json ({"events": [...], "collisions": [...]}) into the raw
events.json list and collisions.jsonl rows of common/raw_format.py.

nucarla events carry a time `t` (s) and either `participants`, an `id` or an `other_id`;
collisions carry the simulator `frame`, `other_id` and a scalar impulse magnitude. Raw
frames are 0-based frame indices (nucarla `idx`), so simulator frames are shifted by the
simulator frame of the first record.

Inputs : nucarla events dict, first simulator frame, fps, ego actor id
Outputs: raw event dicts, raw collision dicts
Used by: run.py
"""
from __future__ import annotations

from typing import Any

PARTICIPANT_KEYS = ("id", "other_id")


def event_participants(event: dict[str, Any]) -> list[int]:
    """Actor ids named by one nucarla event (participants are ids or {"id": ..., ...} dicts)."""
    ids = [p["id"] if isinstance(p, dict) else p for p in event.get("participants") or []]
    ids += [event[key] for key in PARTICIPANT_KEYS if event.get(key) is not None]
    return [int(i) for i in ids]


def convert_event(event: dict[str, Any], fps: float, source: str) -> dict[str, Any]:
    """Raw event {type, frame, t_s, participants, source} of one nucarla event."""
    t_s = float(event["t"])
    return {"type": event["event"], "frame": int(round(t_s * fps)), "t_s": t_s,
            "participants": event_participants(event), "source": source}


def convert_collision(collision: dict[str, Any], first_sim_frame: int, ego_actor_id: int) -> dict[str, Any]:
    """
    Raw collision row of one nucarla ego collision. The impulse vector is unknown: its
    magnitude goes in x (only collision presence and time are used downstream).
    """
    return {"frame": int(collision["frame"]) - first_sim_frame, "t_s": float(collision["t"]),
            "actor_id": ego_actor_id, "other_id": int(collision["other_id"]),
            "impulse": [float(collision.get("impulse") or 0.0), 0.0, 0.0]}


def first_collision_frame(collisions: list[dict[str, Any]]) -> int | None:
    """Earliest raw collision frame, or None without collisions."""
    return min((c["frame"] for c in collisions), default=None)
