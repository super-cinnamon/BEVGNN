"""
sampling.py

Deterministic subsampling of image rows for the checks that open images (instance
images, ego masks), so that the audit cost stays bounded (audit.yaml max_images_checked).

Inputs : sample_data rows, maximum count
Outputs: evenly spaced subset of rows; scene name of a dataset file
Used by: identity.py, ego.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def evenly_spaced(rows: list[dict], max_count: int) -> list[dict]:
    """At most `max_count` rows, evenly spaced over the list (keeps order)."""
    if len(rows) <= max_count:
        return rows
    index = np.linspace(0, len(rows) - 1, max_count).round().astype(int)
    return [rows[i] for i in index]


def channel_rows(sample_data: list[dict], prefix: str) -> list[dict]:
    """sample_data rows whose channel starts with `prefix` (e.g. 'INST_')."""
    return [row for row in sample_data if row.get("channel", "").startswith(prefix)]


def scene_of_file(filename: str) -> str:
    """Scene name of a sample file named <scene>__<channel>__<frame>.<ext>."""
    return Path(filename).name.split("__", 1)[0]
