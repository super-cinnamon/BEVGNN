"""
config_schema.py

Typed schema of configs/caching.yaml (spec §14).

Inputs : configs/caching.yaml
Outputs: CachingConfig
Used by: caching/, scripts/build_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class CachingConfig:
    """Formats, model version, edge rules, recall checkpoint and cleanup settings."""

    formats: list[str]
    model_version: str
    edge_rules: list[str]
    risky_recall_min: float
    cleanup_dirs: list[str]
    cleanup_dry_run: bool


def load_caching_config(path: str = "caching.yaml") -> CachingConfig:
    """Load configs/caching.yaml."""
    return load_config(path, CachingConfig)
