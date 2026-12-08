"""
run_perception_cache.py

Runs frozen perception over every 10 Hz sample of a scene and stores the FrameQueries
(spec §14): cache/<format>/<model_ver>/<scene>.pt. The perception runner is injected.

Inputs : sample tokens of a scene (time order), a runner `sample_token -> FrameQueries`
Outputs: torch file holding a list of plain dicts (numpy arrays), one per sample
Used by: caching/stage2.py, run_graph_cache.py (load_perception_cache)
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import FrameQueries

log = get_logger(__name__)

PerceptionRunner = Callable[[str], FrameQueries]


def run_perception_cache(sample_tokens: list[str], perceive: PerceptionRunner, out_path: Path) -> Path:
    """
    Perceive every sample and save the results.

    Args:
        sample_tokens: samples of one scene, in time order.
        perceive:      runner returning the FrameQueries of a sample.
        out_path:      cache file (perception_cache_path).

    Returns:
        out_path.
    """
    frames = [asdict(perceive(token)) for token in sample_tokens]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(frames, out_path)
    log.info("cached perception of %d samples to %s", len(frames), out_path)
    return Path(out_path)


def load_perception_cache(path: Path) -> list[FrameQueries]:
    """Read a perception cache back into FrameQueries (time order)."""
    return [FrameQueries(**frame) for frame in torch.load(path, weights_only=False)]
