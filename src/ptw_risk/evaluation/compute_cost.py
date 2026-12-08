"""
compute_cost.py

Compute cost per format (spec §17): number of visual tokens fed to the VLM and measured
inference time.

Visual tokens follow the Qwen-VL patching: each view is cut into patch_px x patch_px
patches and spatial_merge x spatial_merge patches are merged into one token, so a view of
W x H gives ceil(W / (patch_px * merge)) * ceil(H / (patch_px * merge)) tokens (verify the
patch size of the released Qwen-Drive encoder, spec §22).

Inputs : view sizes per format (configs/formats/budget.yaml derived_sizes), a callable to time
Outputs: token counts, timing statistics (milliseconds)
Used by: evaluation/benchmark_report.py
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from ptw_risk.evaluation.config_schema import ComputeConfig


def view_tokens(width_px: int, height_px: int, cfg: ComputeConfig) -> int:
    """Visual tokens of one view."""
    token_px = cfg.patch_px * cfg.spatial_merge
    return math.ceil(width_px / token_px) * math.ceil(height_px / token_px)


def format_tokens(sizes: dict[str, dict[str, int]], cfg: ComputeConfig) -> dict[str, int]:
    """
    Visual tokens per format.

    Args:
        sizes: format -> {"views", "width", "height"} (budget.yaml derived_sizes).

    Returns:
        format -> total tokens over all views.
    """
    return {name: s["views"] * view_tokens(s["width"], s["height"], cfg) for name, s in sizes.items()}


def time_inference(run: Callable[[Any], Any], inputs: Any, cfg: ComputeConfig) -> dict[str, float]:
    """
    Wall-clock time of `run(inputs)` after warm-up (synchronises CUDA if available).

    Returns:
        {"mean_ms", "std_ms"}.
    """
    for _ in range(cfg.warmup_runs):
        run(inputs)
    times_ms = []
    for _ in range(cfg.timed_runs):
        start = time.perf_counter()
        run(inputs)
        synchronise_cuda()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return {"mean_ms": float(np.mean(times_ms)), "std_ms": float(np.std(times_ms))}


def synchronise_cuda() -> None:
    """Wait for queued CUDA work so timings are real (no-op without CUDA)."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
