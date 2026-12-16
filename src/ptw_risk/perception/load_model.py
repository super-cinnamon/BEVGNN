"""
load_model.py

Loads the released Qwen-Drive-1.0 perception path (spec §10.2): the shared VLM
(`Qwen-Drive-1.0-4B`, root of the release directory) and the BEV perception head
(`perception/` subfolder). The Planning Expert weights are never loaded; the randomly
initialised expert module the VLM wrapper creates is deleted, as in the official
scripts/run_perception.py.

The official packages (`qwen_drive`, `qwen_drive_perception`) and `transformers` are
imported lazily, so the rest of the project works without them.

Inputs : PathsConfig (qwen_drive_repo, qwen_drive_checkpoint), QwenDriveConfig
Outputs: PerceptionBundle (perception model with VLM attached, processor)
Used by: train_stage1.py, caching/run_perception_cache.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ptw_risk.common.config import PathsConfig
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.class_head import replace_class_layers
from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.heads_config import disable_occupancy
from ptw_risk.perception.official_projection import install_projection_routing
from ptw_risk.perception.trainable_ops import install_trainable_ops

log = get_logger(__name__)


@dataclass
class PerceptionBundle:
    """The loaded perception model, its VLM and the official prompt processor."""

    model: Any
    vlm: Any
    processor: Any


def add_official_code_to_path(paths: PathsConfig) -> None:
    """Make `qwen_drive` and `qwen_drive_perception` importable from external/ (src layout)."""
    src = str(Path(paths.qwen_drive_repo) / "src")
    if not Path(src).exists():
        raise FileNotFoundError(f"official Qwen-Drive code not found at {src}; see external/README.md")
    if src not in sys.path:
        sys.path.insert(0, src)


def torch_dtype(name: str) -> Any:
    """torch dtype from its config name (e.g. "bfloat16")."""
    import torch

    return getattr(torch, name)


def load_vlm(paths: PathsConfig, cfg: QwenDriveConfig) -> Any:
    """Load the shared VLM only (no planner directory passed, expert module removed)."""
    from qwen_drive import QwenDriveForPlanning

    holder = QwenDriveForPlanning.from_pretrained(
        Path(paths.qwen_drive_checkpoint) / cfg.vlm_subdir,
        dtype=torch_dtype(cfg.dtype),
        attn_implementation=cfg.attn_implementation,
    )
    vlm = holder.vlm
    del holder.planning_expert
    return vlm


def raise_processor_pixel_cap(max_pixels: int) -> None:
    """
    Raise the official processor's per-image pixel cap (dataset.smart_resize max_pixels,
    1,638,400 by default), which would otherwise shrink the 2346 x 1173 equirect view.

    The module-level function is wrapped, not edited: `_patchify` looks it up at call time.
    """
    import functools

    from qwen_drive_perception import dataset as official_dataset

    original = getattr(official_dataset.smart_resize, "__wrapped_original__", official_dataset.smart_resize)
    wrapped = functools.partial(original, max_pixels=max_pixels)
    wrapped.__wrapped_original__ = original
    official_dataset.smart_resize = wrapped


def load_processor(paths: PathsConfig, cfg: QwenDriveConfig, image_size_px: tuple[int, int] | None = None) -> Any:
    """
    The official PerceptionProcessor around the release tokenizer.

    The processor resizes every view to `image_size_px` (width, height), so it must be
    built per format: 896 x 512 for nuscenes6, the matched-budget size for the others
    (configs/formats/budget.yaml). None means the official input size.
    """
    from qwen_drive_perception.dataset import PerceptionProcessor
    from transformers import AutoTokenizer

    raise_processor_pixel_cap(cfg.processor_max_pixels)

    tokenizer = AutoTokenizer.from_pretrained(Path(paths.qwen_drive_checkpoint) / cfg.vlm_subdir)
    size = image_size_px or (cfg.input_width_px, cfg.input_height_px)
    return PerceptionProcessor(tokenizer, image_size=size)


def load_perception(paths: PathsConfig, cfg: QwenDriveConfig, fine_classes: list[str] | None = None,
                    image_size_px: tuple[int, int] | None = None) -> PerceptionBundle:
    """
    Load the perception path and apply our wrapper changes.

    Args:
        paths: project paths.
        cfg:   wrapper config.
        fine_classes: if given, the class layer is replaced (class_head.py); None keeps
                      the official 7 classes (zero-shot runs, milestone M4).
        image_size_px: (width, height) of the format's views; None = official 896 x 512.

    Returns:
        PerceptionBundle on cfg.device, occupancy disabled, projections routed, custom ops
        differentiable (trainable_ops.py).
    """
    add_official_code_to_path(paths)
    from qwen_drive_perception import QwenDrivePerception

    vlm = load_vlm(paths, cfg)
    model = QwenDrivePerception.from_pretrained(
        Path(paths.qwen_drive_checkpoint) / cfg.perception_subdir, dtype=torch_dtype(cfg.dtype)
    )
    processor = load_processor(paths, cfg, image_size_px)
    model.attach(vlm, processor)
    disable_occupancy(model, cfg)
    install_projection_routing(model, cfg)
    install_trainable_ops()  # the release's CUDA ops are forward-only; same outputs, plus gradients
    if fine_classes is not None:
        replace_class_layers(model, fine_classes, cfg)
    model.to(cfg.device)
    vlm.to(cfg.device)
    log.info("loaded Qwen-Drive perception from %s", paths.qwen_drive_checkpoint)
    return PerceptionBundle(model=model, vlm=vlm, processor=processor)
