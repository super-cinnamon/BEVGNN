"""
class_head.py

Replaces the official 7-class detection layer (the last Linear of every decoder layer's
classification branch) with one sized to our fine classes plus attributes, keeping all
box-regression weights (spec §10.2).

Output channels of the new layer: [fine classes (C) | attributes (A)].
Initialisation: a fine class copies the weight row and bias of the official class named in
`class_init_from` (e.g. motorcycle <- bicycle, car <- vehicle); every other row is zero
with the focal-loss prior bias -log((1 - p) / p) (Lin et al. 2017, RetinaNet §4.1).

Inputs : official model, fine class names, wrapper config
Outputs: the model, modified in place
Used by: train_stage1.py, load_model.py
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.module_paths import get_module, resolve_attr, set_attr

log = get_logger(__name__)


def prior_bias(prior_prob: float) -> float:
    """Bias giving sigmoid(bias) = prior_prob (RetinaNet initialisation)."""
    return -math.log((1.0 - prior_prob) / prior_prob)


def source_rows(fine_classes: list[str], cfg: QwenDriveConfig) -> list[int]:
    """
    Official class index to copy for every new output row (-1 = no source).

    Args:
        fine_classes: our class names in index order (dataset/categories.yaml).
        cfg: wrapper config (official class list, class_init_from, attribute_names).

    Returns:
        [C + A] list of indices into the official class layer.
    """
    rows = []
    for name in fine_classes:
        source = cfg.class_init_from.get(name)
        rows.append(cfg.official_det_classes.index(source) if source is not None else -1)
    return rows + [-1] * len(cfg.attribute_names)


def build_new_linear(old: nn.Linear, rows: list[int], prior_prob: float) -> nn.Linear:
    """
    A Linear(old.in_features, len(rows)) initialised from `old` row by row.

    Args:
        old:  official class layer.
        rows: source row per new output (-1: zero weight, prior bias).
        prior_prob: initial probability of rows without a source.

    Returns:
        New nn.Linear on the same device / dtype.
    """
    new = nn.Linear(old.in_features, len(rows), bias=True).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.bias.fill_(prior_bias(prior_prob))
        for out_index, src in enumerate(rows):
            if src >= 0:
                new.weight[out_index] = old.weight[src]
                new.bias[out_index] = old.bias[src]
    return new


def replace_class_layers(model: nn.Module, fine_classes: list[str], cfg: QwenDriveConfig) -> int:
    """
    Replace the class layer of every decoder layer's classification branch.

    Args:
        model: QwenDrivePerception (or a module with the configured paths).
        fine_classes: our class names in index order.
        cfg: wrapper config.

    Returns:
        Number of output channels of the new layers (C + A).
    """
    branches = get_module(model, cfg.class_layer_parent)
    rows = source_rows(fine_classes, cfg)
    for layer_index in range(len(branches)):
        path = f"{cfg.class_layer_parent}.{layer_index}.{cfg.class_layer_index}"
        old = get_module(model, path)
        if not isinstance(old, nn.Linear):
            raise TypeError(f"{path} is {type(old).__name__}, expected the class nn.Linear")
        set_attr(model, path, build_new_linear(old, rows, cfg.new_logit_prior))
    update_num_classes(model, len(rows), cfg)
    log.info("replaced %d class layers: %d classes + %d attributes", len(branches), len(fine_classes),
             len(cfg.attribute_names))
    return len(rows)


def update_num_classes(model: nn.Module, num_outputs: int, cfg: QwenDriveConfig) -> None:
    """Keep the head's bookkeeping attributes (num_classes, cls_out_channels) consistent."""
    for path in cfg.num_classes_attrs:
        parent_path, _, name = path.rpartition(".")
        parent = resolve_attr(model, parent_path) if parent_path else model
        if hasattr(parent, name):
            setattr(parent, name, num_outputs)
        else:
            log.warning("bookkeeping attribute %s not found", path)


def split_logits(logits: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Split new-layer outputs into class and attribute logits.

    Args:
        logits: [..., C + A].
        num_classes: C.

    Returns:
        class_logits [..., C], attribute_logits [..., A].
    """
    return logits[..., :num_classes], logits[..., num_classes:]
