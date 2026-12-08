"""
mask_io.py

Read and write lossless label masks (PNG): single-channel uint8/uint16 masks and the
3-channel CARLA instance-segmentation images (R = semantic tag, G/B = instance id).

Inputs : paths, integer arrays
Outputs: PNG files / arrays
Used by: export/ego_masks.py, export/visibility.py, formats/resample.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_mask(mask: np.ndarray, path: str | Path) -> None:
    """Write a single-channel uint8 or uint16 mask [H, W] as PNG (lossless)."""
    if mask.dtype not in (np.uint8, np.uint16):
        raise TypeError(f"mask must be uint8 or uint16, got {mask.dtype}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask):
        raise OSError(f"cannot write mask {path}")


def read_mask(path: str | Path) -> np.ndarray:
    """Read a single-channel PNG mask unchanged (uint8 or uint16) [H, W]."""
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"cannot read mask {path}")
    return mask


def read_instance_png(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Decode a CARLA instance-segmentation PNG.

    CARLA encodes the semantic tag in R and the instance id in G + 256 * B (verify with the
    CARLA version in use, spec §22).

    Returns:
        semantic_tag: [H, W] uint8.
        instance_id:  [H, W] int32.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise FileNotFoundError(f"cannot read instance image {path}")
    blue, green, red = bgr[..., 0].astype(np.int32), bgr[..., 1].astype(np.int32), bgr[..., 2]
    return red.astype(np.uint8), green + 256 * blue


def write_instance_png(semantic_tag: np.ndarray, instance_id: np.ndarray, path: str | Path) -> None:
    """Inverse of `read_instance_png` (used by tests and re-encoding tools)."""
    bgr = np.stack([instance_id // 256, instance_id % 256, semantic_tag], axis=-1).astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"cannot write instance image {path}")
