"""
event.py

Builds and writes the `event` extension table (spec §6.3): collisions (from the collision
sensor) and scenario triggers (from events.json), with participants and source
(script / human). Real-data hand labels use the same table (real_data/hand_labels.py).

Inputs : RawScene (events, collisions), selected frames
Outputs: EVENT_COLUMNS DataFrame; ext/event/<scene>.parquet
Used by: export_scene.py; consumed by labels/collisions.py, evaluation/
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ptw_risk.common.schemas import EVENT_COLUMNS
from ptw_risk.common.tokens import instance_token, sample_token
from ptw_risk.export.ext_tables.ext_io import write_ext_table
from ptw_risk.export.raw_reader import RawScene

TABLE = "event"
US_PER_S = 1e6
SCRIPT_SOURCE = "script"
COLLISION_EVENT = "collision"


def nearest_sample(frame: int, sample_frames: list[int]) -> int | None:
    """Sample frame closest to a tick (events can fall between samples)."""
    if not sample_frames:
        return None
    return min(sample_frames, key=lambda f: abs(f - frame))


def event_row(scene: RawScene, event_type: str, frame: int, t_s: float, participants: list[int],
              source: str, sample_frames: list[int]) -> dict:
    """One EVENT_COLUMNS row; participants become ';'-joined instance tokens."""
    near = nearest_sample(frame, sample_frames)
    return {"scene_token": None, "event_type": event_type, "t_us": int(round(t_s * US_PER_S)),
            "sample_token": sample_token(scene.name, near) if near is not None else None,
            "participants": ";".join(instance_token(scene.name, int(a)) for a in participants if a is not None),
            "source": source}


def build_events(scene: RawScene, frames: list[dict[str, Any]], scene_tok: str) -> pd.DataFrame:
    """
    Event table of one scene: scripted events then collision-sensor events.

    Args:
        scene:     raw scene.
        frames:    selected sample frames (for the nearest sample token).
        scene_tok: scene token.
    """
    sample_frames = [int(f["frame"]) for f in frames]
    rows = [event_row(scene, e["type"], int(e["frame"]), float(e["t_s"]), e.get("participants", []),
                      e.get("source", SCRIPT_SOURCE), sample_frames) for e in scene.events]
    rows += [event_row(scene, COLLISION_EVENT, int(c["frame"]), float(c["t_s"]), [c["actor_id"], c.get("other_id")],
                       SCRIPT_SOURCE, sample_frames) for c in scene.collisions]
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["scene_token"] = scene_tok
    return df


def write_events(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/event/<scene>.parquet."""
    return write_ext_table(df, EVENT_COLUMNS, data_root, TABLE, scene_name)
