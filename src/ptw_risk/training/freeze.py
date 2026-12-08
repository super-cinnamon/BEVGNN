"""
freeze.py

Freeze / unfreeze parameters by name prefix (spec §16): every stage lists the modules it
trains in its config; everything else is frozen.

Inputs : nn.Module, list of parameter-name prefixes
Outputs: requires_grad flags set in place; logged counts
Used by: training/stage3_train.py, training/stage4_joint.py, perception/train_stage1.py
"""
from __future__ import annotations

from torch import nn

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def matches_prefix(name: str, prefixes: list[str]) -> bool:
    """True if the parameter name starts with any of the prefixes."""
    return any(name.startswith(prefix) for prefix in prefixes)


def apply_freeze(model: nn.Module, trainable_prefixes: list[str]) -> None:
    """
    Freeze every parameter, then unfreeze those whose name starts with a listed prefix.

    Args:
        model:              module to modify in place.
        trainable_prefixes: e.g. ["det_decoder.", "bev_transformer."]; [""] trains everything.
    """
    for name, param in model.named_parameters():
        param.requires_grad = matches_prefix(name, trainable_prefixes)
    trainable, total = count_parameters(model)
    log.info("trainable parameters: %d / %d (prefixes %s)", trainable, total, trainable_prefixes)
    if trainable == 0:
        log.warning("no parameter matches the trainable prefixes %s", trainable_prefixes)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) numbers of scalar parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
