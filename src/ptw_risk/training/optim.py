"""
optim.py

Optimiser parameter groups with per-module learning rates (spec §16, e.g. "head at a
learning rate 20x that of the VLM").

Inputs : nn.Module, list of LrGroup (prefixes, lr, weight decay)
Outputs: parameter-group dicts for torch.optim; AdamW optimisers
Used by: training/, perception/train_stage1.py, perception/train_stage1b.py
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class LrGroup:
    """Parameters whose name starts with any prefix get this learning rate and weight decay."""

    prefixes: list[str]
    lr: float
    weight_decay: float


def build_param_groups(model: nn.Module, groups: list[LrGroup]) -> list[dict]:
    """
    Assign every trainable parameter to the first group with a matching prefix.

    Args:
        model:  module (frozen parameters are skipped).
        groups: ordered LrGroup list.

    Returns:
        List of {"params", "lr", "weight_decay"} dicts (empty groups are dropped).

    Raises:
        ValueError if a trainable parameter matches no group (forces explicit configs).
    """
    buckets: list[list[nn.Parameter]] = [[] for _ in groups]
    for name, param in model.named_parameters():
        if param.requires_grad:
            buckets[group_index(name, groups)].append(param)
    result = []
    for group, params in zip(groups, buckets):
        log.info("lr group %s: %d tensors, lr %.2e", group.prefixes, len(params), group.lr)
        if params:
            result.append({"params": params, "lr": group.lr, "weight_decay": group.weight_decay})
    return result


def group_index(name: str, groups: list[LrGroup]) -> int:
    """Index of the first group whose prefixes match `name`."""
    for index, group in enumerate(groups):
        if any(name.startswith(prefix) for prefix in group.prefixes):
            return index
    raise ValueError(f"trainable parameter {name!r} matches no lr group")


def make_adamw(model: nn.Module, groups: list[LrGroup]) -> torch.optim.Optimizer:
    """AdamW over the parameter groups of `model`."""
    return torch.optim.AdamW(build_param_groups(model, groups))
