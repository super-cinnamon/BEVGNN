"""
visibility.py

Visible pixels and tight 2D boxes per instance per cube face (spec §6.4), from the
instance-segmentation image. The ego is excluded (it is "self", spec §19).

Inputs : instance id image [H, W] (int), set of agent actor ids
Outputs: rows of common/schemas.VISIBILITY_COLUMNS
Used by: face_files.py; ext_tables/visibility.py writes the table
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.boxes2d import box_from_mask


def face_visibility(instance_id: np.ndarray, agent_ids: set[int]) -> list[tuple[int, int, np.ndarray]]:
    """
    Visible pixel count and tight box of every agent present in one face image.

    Args:
        instance_id: [H, W] instance ids.
        agent_ids:   actor ids of annotated agents (ego excluded by the caller).

    Returns:
        List of (actor_id, visible_px, box [4] = x1, y1, x2, y2 in pixels).
    """
    ids, counts = np.unique(instance_id, return_counts=True)
    out = []
    for actor_id, count in zip(ids.tolist(), counts.tolist()):
        if actor_id in agent_ids:
            out.append((actor_id, count, box_from_mask(instance_id == actor_id)))
    return out


def visibility_rows(sample_tok: str, face: str, hits: list[tuple[int, int, np.ndarray]],
                    token_of: dict[int, str]) -> list[dict]:
    """VISIBILITY_COLUMNS rows for one face of one sample."""
    return [{"sample_token": sample_tok, "instance_token": token_of[aid], "face": face, "visible_px": int(px),
             "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]} for aid, px, box in hits]
