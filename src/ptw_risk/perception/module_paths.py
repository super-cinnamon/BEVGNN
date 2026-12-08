"""
module_paths.py

Get and set sub-modules / attributes of a model by dotted path ("a.b.3.c", negative
indices allowed for ModuleList / Sequential). Used to reach into the official model
without editing its code.

Inputs : nn.Module, dotted paths
Outputs: sub-modules; in-place replacement
Used by: class_head.py, heads_config.py, extract_queries.py, official_projection.py
"""
from __future__ import annotations

from typing import Any

from torch import nn


def resolve_attr(root: Any, path: str) -> Any:
    """
    Follow a dotted path from `root`; integer parts index ModuleList / Sequential / lists.

    Args:
        root: object to start from (usually an nn.Module).
        path: e.g. "bev_modeling.head.cls_branches.-1".

    Returns:
        The object at the path.
    """
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if is_index(part) else getattr(obj, part)
    return obj


def set_attr(root: Any, path: str, value: Any) -> None:
    """Replace the object at a dotted path (the parent must exist)."""
    parent_path, _, last = path.rpartition(".")
    parent = resolve_attr(root, parent_path) if parent_path else root
    if is_index(last):
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


def get_module(root: nn.Module, path: str) -> nn.Module:
    """`resolve_attr` that checks the result is an nn.Module."""
    module = resolve_attr(root, path)
    if not isinstance(module, nn.Module):
        raise TypeError(f"{path} is a {type(module).__name__}, not an nn.Module")
    return module


def is_index(part: str) -> bool:
    """True for path parts like '3' or '-1'."""
    return part.lstrip("-").isdigit()
