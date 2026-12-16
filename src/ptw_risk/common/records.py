"""
records.py

Small data containers passed between tasks, so that producers and consumers share one
definition.

FrameQueries is produced by perception/extract_queries.py and consumed by matching/,
graphs/ and caching/.

Box layout of `boxes` (ego frame, spec §4), [Q, 10]:
    0 x_m, 1 y_m, 2 z_m, 3 w_m, 4 l_m, 5 h_m, 6 sin_yaw, 7 cos_yaw, 8 vx_mps, 9 vy_mps

Inputs : arrays / tensors
Outputs: dataclasses
Used by: perception/, matching/, graphs/, caching/
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOX_X, BOX_Y, BOX_Z, BOX_W, BOX_L, BOX_H, BOX_SIN, BOX_COS, BOX_VX, BOX_VY = range(10)
BOX_DIM = 10


@dataclass
class FrameQueries:
    """
    Per-frame perception output (spec §10.2, extract_queries.py).

    Attributes:
        sample_token: dataset sample token.
        queries:      [Q, D] decoder query vectors (last decoder layer).
        boxes:        [Q, 10] boxes in the ego frame (layout in the module docstring).
        class_logits: [Q, C] fine-class logits (C from dataset/categories.yaml).
        conf:         [Q] detection confidence in [0, 1].
        map_probs:    [M, H, W] BEV map-class probabilities (dataset/bev_map.yaml grid).
        llm_feats:    [Q, K] pooled language-model features per query (perception/llm_node_features.py),
                      or None when not extracted.
    """

    sample_token: str
    queries: np.ndarray
    boxes: np.ndarray
    class_logits: np.ndarray
    conf: np.ndarray
    map_probs: np.ndarray
    llm_feats: np.ndarray | None = None

    def yaw_rad(self) -> np.ndarray:
        """[Q] box headings, radians, ego frame."""
        return np.arctan2(self.boxes[:, BOX_SIN], self.boxes[:, BOX_COS])

    def select(self, keep: np.ndarray) -> "FrameQueries":
        """Return a copy keeping only queries where the [Q] bool mask `keep` is True."""
        return FrameQueries(self.sample_token, self.queries[keep], self.boxes[keep],
                            self.class_logits[keep], self.conf[keep], self.map_probs,
                            None if self.llm_feats is None else self.llm_feats[keep])
