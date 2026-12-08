"""
image_io.py

Read and write RGB images (JPEG / PNG) with OpenCV, always in RGB channel order.

Inputs : paths, uint8 arrays [H, W, 3]
Outputs: files / arrays
Used by: generation/pass2_render.py, formats/, export/
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB [H, W, 3]; raises if the file cannot be decoded."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image(image_rgb: np.ndarray, path: str | Path, jpeg_quality: int = 95) -> None:
    """
    Write a uint8 RGB image [H, W, 3]; JPEG quality applies to .jpg/.jpeg only.

    Args:
        image_rgb:    [H, W, 3] uint8.
        path:         output file; the suffix selects the codec.
        jpeg_quality: 0..100 (config: dataset/export.yaml).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if Path(path).suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), params):
        raise OSError(f"cannot write image {path}")
