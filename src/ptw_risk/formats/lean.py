"""
lean.py

Lean handling of the format adapter (spec §9.2), kept as a module so the behaviour is
explicit and testable:

- real footage: the GoPro already levels the horizon (world level, ego tilts in the image)
  -> identity;
- synthetic option B (default): cameras are level, lean is metadata only -> identity;
- synthetic option A' (test): ego posed with lean, cameras kept level at the leaned mount
  position -> identity as well (the lateral mount shift is a translation, not a rotation).

VERIFY (spec §22): GoPro levelling may correct roll only, not pitch, on slopes.

Inputs : source kind, rays [..., 3]
Outputs: rotation [3, 3] (identity), rays unchanged
Used by: formats/build_format.py
"""
from __future__ import annotations

import numpy as np

SOURCE_KINDS = ("real_levelled", "synthetic_b", "synthetic_a_prime")


def lean_correction(source_kind: str) -> np.ndarray:
    """
    Rotation [3, 3] to apply to rig-frame rays before sampling the source frame.

    Args:
        source_kind: one of SOURCE_KINDS.

    Returns:
        Identity for every supported source (see module docstring).
    """
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unknown source kind {source_kind!r}; known: {SOURCE_KINDS}")
    return np.eye(3)


def apply_lean_correction(rays: np.ndarray, source_kind: str) -> np.ndarray:
    """Rotate rays [..., 3] by `lean_correction(source_kind)` (a no-op today)."""
    return rays @ lean_correction(source_kind).T
