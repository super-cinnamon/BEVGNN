"""
adapters.py

Default runners plugged into Stage 2: perception (frozen Qwen-Drive, perception/) and the
360 tracker (tracking/). They are imported lazily so that caching/ stays usable (and
testable) without the models; tests inject fakes instead.

Expected entry points (provided by the perception and tracking tasks):
    ptw_risk.perception.extract_queries.extract_sample_queries(fmt, scene, sample_token) -> FrameQueries
    ptw_risk.tracking.run_tracker.track_scene(scene) -> MOT DataFrame (equirect frames)

Inputs : none (lazy imports)
Outputs: Runners
Used by: caching/stage2.py, scripts/build_cache.py
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from ptw_risk.common.records import FrameQueries

PerceiveFn = Callable[[str, str, str], FrameQueries]   # (format, scene name, sample token)
TrackFn = Callable[[str], pd.DataFrame]                 # scene name -> MOT rows


@dataclass(frozen=True)
class Runners:
    """Perception and tracking runners used by Stage 2."""

    perceive: PerceiveFn
    track: TrackFn


def import_function(module_name: str, function_name: str) -> Callable:
    """Import `module.function`, failing with a message naming the missing entry point."""
    module = importlib.import_module(module_name)
    if not hasattr(module, function_name):
        raise ImportError(f"{module_name} has no '{function_name}' (Stage 2 entry point, see caching/adapters.py)")
    return getattr(module, function_name)


def default_runners() -> Runners:
    """Runners backed by perception/extract_queries.py and tracking/run_tracker.py."""
    return Runners(
        perceive=import_function("ptw_risk.perception.extract_queries", "extract_sample_queries"),
        track=import_function("ptw_risk.tracking.run_tracker", "track_scene"),
    )
