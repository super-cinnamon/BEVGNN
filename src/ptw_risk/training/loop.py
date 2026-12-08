"""
loop.py

Generic epoch loop: train, validate, early stopping on a monitored metric, best / last
checkpoints and a per-epoch history (spec §16). Task code supplies two callables:

    train_step(model, batch) -> dict of scalar loss tensors with key "total"
    evaluate(model, loader)  -> dict of float metrics (must contain cfg.monitor)

Inputs : model, optimiser, data loaders, LoopConfig, output directory
Outputs: <out_dir>/best.pt, <out_dir>/last.pt, <out_dir>/history.json; FitResult
Used by: training/stage3_train.py, training/stage4_joint.py, perception/train_stage1.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import Tensor, nn

from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.training.checkpoints import save_checkpoint
from ptw_risk.training.config_schema import LoopConfig

log = get_logger(__name__)

TrainStep = Callable[[nn.Module, Any], dict[str, Tensor]]
Evaluate = Callable[[nn.Module, Iterable], dict[str, float]]


@dataclass(frozen=True)
class LoopParts:
    """What the loop needs besides the model: optimiser, loaders and the two callables."""

    optimizer: torch.optim.Optimizer
    train_loader: Iterable
    val_loader: Iterable
    train_step: TrainStep
    evaluate: Evaluate


@dataclass
class FitResult:
    """Outcome of `fit`: best epoch / metric value and the per-epoch history."""

    best_epoch: int = -1
    best_value: float = math.nan
    history: list[dict[str, float]] = field(default_factory=list)


def fit(model: nn.Module, parts: LoopParts, cfg: LoopConfig, out_dir: str | Path) -> FitResult:
    """
    Train until `cfg.max_epochs` or until `cfg.patience` epochs without improvement.

    Args:
        model:   module to train (already on its device).
        parts:   optimiser, loaders, train_step, evaluate.
        cfg:     loop settings.
        out_dir: directory for checkpoints and history.

    Returns:
        FitResult; the best weights are in <out_dir>/best.pt.
    """
    out_dir = Path(out_dir)
    result = FitResult()
    for epoch in range(cfg.max_epochs):
        train_loss = train_one_epoch(model, parts, cfg, epoch)
        metrics = validate(model, parts)
        result.history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        save_checkpoint(out_dir / "last.pt", model, parts.optimizer, epoch, metrics)
        if is_improvement(metrics[cfg.monitor], result.best_value, cfg.mode):
            result.best_epoch, result.best_value = epoch, metrics[cfg.monitor]
            save_checkpoint(out_dir / "best.pt", model, parts.optimizer, epoch, metrics)
        write_json(result.history, out_dir / "history.json")
        if epoch - result.best_epoch >= cfg.patience:
            log.info("early stopping at epoch %d (best %d)", epoch, result.best_epoch)
            break
    return result


def train_one_epoch(model: nn.Module, parts: LoopParts, cfg: LoopConfig, epoch: int) -> float:
    """One pass over the training loader; returns the mean total loss."""
    model.train()
    total, steps = 0.0, 0
    for step, batch in enumerate(parts.train_loader):
        loss = optimisation_step(model, parts, batch, cfg.grad_clip_norm)
        total, steps = total + loss, steps + 1
        if step % cfg.log_every_steps == 0:
            log.info("epoch %d step %d loss %.4f", epoch, step, loss)
    return total / max(steps, 1)


def optimisation_step(model: nn.Module, parts: LoopParts, batch: Any, grad_clip_norm: float) -> float:
    """Forward, backward, gradient clipping, optimiser step; returns the total loss value."""
    parts.optimizer.zero_grad(set_to_none=True)
    loss = parts.train_step(model, batch)["total"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip_norm)
    parts.optimizer.step()
    return float(loss.detach())


def validate(model: nn.Module, parts: LoopParts) -> dict[str, float]:
    """Run `evaluate` in eval mode without gradients and log the metrics."""
    model.eval()
    with torch.no_grad():
        metrics = parts.evaluate(model, parts.val_loader)
    log.info("validation: %s", {k: round(v, 4) for k, v in metrics.items()})
    return metrics


def is_improvement(value: float, best: float, mode: str) -> bool:
    """True if `value` beats `best` (NaN best = nothing yet; NaN value never improves)."""
    if math.isnan(value):
        return False
    if math.isnan(best):
        return True
    return value > best if mode == "max" else value < best
