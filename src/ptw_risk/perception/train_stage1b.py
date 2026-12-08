"""
train_stage1b.py

Optional Stage 1b (spec §16): Stage 1 plus LoRA adapters on the VLM, with the VLM side
(LoRA + vision encoder) at `vlm_lr_ratio` (1/20) of the head learning rate, and general
images mixed in to limit forgetting. Run only if Stage 1 is clearly insufficient.

LoRA uses `peft` (lazy import). The forgetting guard is a caller-supplied step on general
images (e.g. the VLM's own next-token loss on VQA data); without it Stage 1b trains on the
driving data only and logs a warning.

Inputs : PerceptionBundle (after Stage 1), Stage1Dataset, Stage1bConfig
Outputs: checkpoints under the run directory
Used by: scripts/train_perception.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.config_schema import LoraConfig, QwenDriveConfig, Stage1bConfig
from ptw_risk.perception.train_stage1 import LossContext, optimisation_step, stage1_loss, trainable_parameters

log = get_logger(__name__)


def add_lora(vlm: nn.Module, cfg: LoraConfig) -> nn.Module:
    """
    Wrap the VLM's target linear layers with LoRA adapters (peft); base weights stay frozen.

    Returns:
        The peft-wrapped VLM.
    """
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model

    peft_cfg = PeftLoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                              target_modules=list(cfg.target_modules))
    return get_peft_model(vlm, peft_cfg)


def stage1b_lr_groups(cfg: Stage1bConfig) -> list[Any]:
    """Head at head_lr, VLM side (LoRA + encoder) at head_lr * vlm_lr_ratio."""
    from ptw_risk.training.optim import LrGroup

    return [
        LrGroup(prefixes=list(cfg.head_prefixes), lr=cfg.head_lr, weight_decay=cfg.weight_decay),
        LrGroup(prefixes=list(cfg.vlm_prefixes), lr=cfg.head_lr * cfg.vlm_lr_ratio, weight_decay=cfg.weight_decay),
    ]


def build_stage1b_optimizer(model: nn.Module, cfg: Stage1bConfig) -> torch.optim.Optimizer:
    """Unfreeze head + VLM-side trainables (LoRA params keep their own requires_grad) and build AdamW."""
    from ptw_risk.training.freeze import apply_freeze
    from ptw_risk.training.optim import build_param_groups

    apply_freeze(model, list(cfg.head_prefixes))
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
    return torch.optim.AdamW(build_param_groups(model, stage1b_lr_groups(cfg)))


def is_general_step(rng: np.random.Generator, ratio: float) -> bool:
    """True with probability `ratio`: this step uses a general image instead of driving data."""
    return bool(rng.random() < ratio)


def train_stage1b(bundle: Any, dataset: Any, qcfg: QwenDriveConfig, cfg: Stage1bConfig, ctx: LossContext,
                  out_dir: Path, general_step: Callable[[], Tensor] | None = None) -> Path:
    """
    Stage 1b training loop (batch size 1).

    Args:
        bundle:  PerceptionBundle after Stage 1 (class layer already replaced).
        dataset: Stage1Dataset.
        qcfg, cfg: wrapper and Stage 1b configs.
        ctx:     loss context.
        out_dir: run directory.
        general_step: optional zero-argument callable returning a loss on general images.

    Returns:
        Path of the last checkpoint.
    """
    from ptw_risk.perception.extract_queries import install_query_tap
    from ptw_risk.perception.official_forward import forward_with_grad
    from ptw_risk.training.checkpoints import save_checkpoint

    bundle.model.attach(add_lora(bundle.vlm, cfg.lora), bundle.processor)
    optimizer = build_stage1b_optimizer(bundle.model, cfg)
    params = trainable_parameters(bundle.model)
    tap = install_query_tap(bundle.model, qcfg, detach=False)
    rng = np.random.default_rng(cfg.seed)
    if general_step is None:
        log.warning("stage 1b without general images: forgetting is not guarded")
    path = Path(out_dir) / "stage1b_last.pt"
    for epoch in range(cfg.epochs):
        dataset.set_epoch(epoch)
        total = 0.0
        for index in range(len(dataset)):
            if general_step is not None and is_general_step(rng, cfg.general_image_ratio):
                loss = general_step()
            else:
                sample = dataset[index]
                loss = stage1_loss(forward_with_grad(bundle, sample, tap, qcfg), sample, ctx)["total"]
            total += optimisation_step(loss, optimizer, params, cfg.grad_clip_norm)
        save_checkpoint(path, bundle.model, optimizer, epoch, {"train_loss": total / max(len(dataset), 1)})
    tap.remove()
    return path
