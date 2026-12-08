"""
mot_io.py

Read and write MOTChallenge-style text files:
    frame, id, x, y, w, h, conf, class, visibility, unused
Frames are 1-based as in MOTChallenge. Boxes on equirect frames may cross the seam
(x + w > W, spec §6.4).

Inputs : DataFrames with MOT_COLUMNS, paths
Outputs: text files / DataFrames
Used by: export/mot_tracks.py, tracking/, evaluation/tracking.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MOT_COLUMNS = ["frame", "track_id", "x", "y", "w", "h", "conf", "cls", "vis", "unused"]


def read_mot(path: str | Path) -> pd.DataFrame:
    """Read a MOT file into a DataFrame with MOT_COLUMNS (empty file -> empty frame)."""
    path = Path(path)
    if path.stat().st_size == 0:
        return pd.DataFrame(columns=MOT_COLUMNS)
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, : len(MOT_COLUMNS)]
    df.columns = MOT_COLUMNS[: df.shape[1]]
    for missing in MOT_COLUMNS[df.shape[1]:]:
        df[missing] = -1
    return df.astype({"frame": int, "track_id": int})


def write_mot(df: pd.DataFrame, path: str | Path) -> None:
    """Write a DataFrame (needs at least frame, track_id, x, y, w, h) as a MOT file."""
    out = df.copy()
    for column, default in (("conf", 1.0), ("cls", -1), ("vis", -1), ("unused", -1)):
        if column not in out:
            out[column] = default
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out[MOT_COLUMNS].sort_values(["frame", "track_id"]).to_csv(path, header=False, index=False)
