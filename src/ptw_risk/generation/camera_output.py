"""
camera_output.py

Turns CARLA camera images into the raw image files of common/raw_format.py:
RGB as JPEG in images/<CHANNEL>/<frame>.jpg, instance segmentation as lossless PNG in
inst/<CHANNEL>/<frame>.png (R = semantic tag, G + 256 B = actor id).

Inputs : carla.Image objects or BGRA arrays [H, W, 4] uint8, actor-id remapping
Outputs: image files
Used by: generation/pass2_render.py, generation/pass1_simulate.py (single-pass mode)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from ptw_risk.common import raw_format as rf
from ptw_risk.common.io.image_io import write_image
from ptw_risk.common.io.mask_io import write_instance_png


def carla_image_to_bgra(image: Any) -> np.ndarray:
    """carla.Image -> [H, W, 4] uint8 BGRA (CARLA's raw buffer layout)."""
    buffer = np.frombuffer(image.raw_data, dtype=np.uint8)
    return buffer.reshape(image.height, image.width, 4)


def bgra_to_rgb(bgra: np.ndarray) -> np.ndarray:
    """[H, W, 4] BGRA -> [H, W, 3] RGB (contiguous copy)."""
    return np.ascontiguousarray(bgra[..., 2::-1])


def decode_instance_bgra(bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Split a raw instance-segmentation image into semantic tag and actor id.

    VERIFY (spec §22): CARLA 0.9.14+ encodes the tag in R and the actor id in G (low byte)
    and B (high byte).

    Returns:
        tag: [H, W] uint8; actor_id: [H, W] int32.
    """
    tag = bgra[..., 2].astype(np.uint8)
    actor_id = bgra[..., 1].astype(np.int32) + 256 * bgra[..., 0].astype(np.int32)
    return tag, actor_id


def remap_instance_ids(actor_id: np.ndarray, id_map: dict[int, int]) -> np.ndarray:
    """
    Replace replay actor ids by pass-1 actor ids (spec §5.1: ids must match frames.jsonl).

    Ids absent from `id_map` (static world objects, unmatched actors) become 0, so they can
    never be confused with a recorded actor.

    Args:
        actor_id: [H, W] int ids from the replay.
        id_map:   replay id -> pass-1 id.

    Returns:
        [H, W] int32 remapped ids.
    """
    out = np.zeros_like(actor_id, dtype=np.int32)
    for replay_id, recorded_id in id_map.items():
        out[actor_id == replay_id] = recorded_id
    return out


def rgb_path(scene_dir: Path, channel: str, frame: int) -> Path:
    """images/<channel>/<frame>.jpg."""
    return scene_dir / rf.IMAGES_DIR / channel / rf.frame_file_name(frame, ".jpg")


def instance_path(scene_dir: Path, channel: str, frame: int) -> Path:
    """inst/<channel>/<frame>.png."""
    return scene_dir / rf.INSTANCE_DIR / channel / rf.frame_file_name(frame, ".png")


def write_camera_frame(scene_dir: Path, channel: str, sensor_type: str, frame: int, bgra: np.ndarray,
                       id_map: Optional[dict[int, int]], jpeg_quality: int) -> None:
    """
    Write one camera image of one frame.

    Args:
        scene_dir:    raw scene folder.
        channel:      e.g. "CUBE_F".
        sensor_type:  "rgb" or "instance".
        frame:        tick index (same numbering as frames.jsonl).
        bgra:         [H, W, 4] uint8 raw image.
        id_map:       replay id -> pass-1 id (None in single-pass mode: ids already match).
        jpeg_quality: JPEG quality for RGB.
    """
    if sensor_type == "rgb":
        write_image(bgra_to_rgb(bgra), rgb_path(scene_dir, channel, frame), jpeg_quality)
        return
    tag, actor_id = decode_instance_bgra(bgra)
    if id_map is not None:
        actor_id = remap_instance_ids(actor_id, id_map)
    write_instance_png(tag, actor_id, instance_path(scene_dir, channel, frame))
