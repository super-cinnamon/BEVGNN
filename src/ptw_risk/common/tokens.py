"""
tokens.py

Deterministic dataset tokens (32-character hex, nuScenes style) derived from names, so
re-exporting a scene gives identical tokens and tables can be joined across versions.

Inputs : scene names, frame numbers, actor ids, sensor channels
Outputs: token strings
Used by: export/, labels/, real_data/, graphs/
"""
from __future__ import annotations

import uuid

# Fixed namespace so tokens never change between runs (any constant UUID works).
TOKEN_NAMESPACE = uuid.UUID("6f1d3c52-8a0e-4b7e-9d43-2b8f1e5a7c90")


def make_token(*parts: object) -> str:
    """
    Deterministic token from any sequence of parts.

    Example:
        >>> make_token("sample", "scene_0001", 12) == make_token("sample", "scene_0001", 12)
        True
    """
    return uuid.uuid5(TOKEN_NAMESPACE, "/".join(str(p) for p in parts)).hex


def scene_token(scene_name: str) -> str:
    """Token of a scene."""
    return make_token("scene", scene_name)


def sample_token(scene_name: str, frame: int) -> str:
    """Token of the sample of `scene_name` at simulator frame `frame`."""
    return make_token("sample", scene_name, frame)


def instance_token(scene_name: str, actor_id: int) -> str:
    """Token of an actor instance within a scene."""
    return make_token("instance", scene_name, actor_id)


def sample_data_token(scene_name: str, frame: int, channel: str) -> str:
    """Token of one sensor's data at one sample."""
    return make_token("sample_data", scene_name, frame, channel)
