"""
loop.py

Generic epoch loop: train, validate, early stopping on a monitored metric, best / last
checkpoints and a per-epoch history (spec §16). Task code supplies two callables:

    train_step(model, batch) -> dict of scalar loss tensors with key "total"
    evaluate(model, loader)  -> dict of float metrics (must contain cfg.monitor)

An optional MetricSink (common/experiment_log.py, e.g. wandb) receives the step losses
(every key of the loss dict), the per-epoch metrics, and whatever the optional
`epoch_extras(model, epoch)` callable returns (e.g. figures, learned loss weights).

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

from ptw_risk.common.experiment_log import MetricSink
from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.training.checkpoints import save_checkpoint
from ptw_risk.training.config_schema import LoopConfig

log = get_logger(__name__)

TrainStep = Callable[[nn.Module, Any], dict[str, Tensor]]
Evaluate = Callable[[nn.Module, Iterable], dict[str, float]]
EpochExtras = Callable[[nn.Module, int], dict[str, Any]]


@dataclass(frozen=True)
class LoopParts:
    """What the loop needs besides the model: optimiser, loaders, the two callables, a metric sink
    and, optionally, extra per-epoch sink entries (called after validation, sink only)."""

    optimizer: torch.optim.Optimizer
    train_loader: Iterable
    val_loader: Iterable
    train_step: TrainStep
    evaluate: Evaluate
    sink: MetricSink | None = None
    epoch_extras: EpochExtras | None = None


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
        train_loss, train_parts = train_one_epoch(model, parts, cfg, epoch)
        metrics = validate(model, parts)
        result.history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        end_step = global_step(parts, epoch + 1, 0)
        send_epoch_metrics(parts.sink, result.history[-1], end_step)
        if parts.sink is not None:
            extras = {f"train/epoch_{k}": v for k, v in train_parts.items()}
            if parts.epoch_extras is not None:
                with torch.no_grad():
                    extras.update(parts.epoch_extras(model, epoch))
            if extras:
                parts.sink.log(extras, step=end_step)
        save_checkpoint(out_dir / "last.pt", model, parts.optimizer, epoch, metrics)
        if is_improvement(metrics[cfg.monitor], result.best_value, cfg.mode):
            result.best_epoch, result.best_value = epoch, metrics[cfg.monitor]
            save_checkpoint(out_dir / "best.pt", model, parts.optimizer, epoch, metrics)
        write_json(result.history, out_dir / "history.json")
        if epoch - result.best_epoch >= cfg.patience:
            log.info("early stopping at epoch %d (best %d)", epoch, result.best_epoch)
            break
    return result


def train_one_epoch(model: nn.Module, parts: LoopParts, cfg: LoopConfig,
                    epoch: int) -> tuple[float, dict[str, float]]:
    """
    One pass over the training loader.

    Returns:
        mean total loss; mean of every other loss-dict entry (e.g. per-task losses).
    """
    model.train()
    total, steps, sums = 0.0, 0, {}
    for step, batch in enumerate(parts.train_loader):
        losses = optimisation_step(model, parts, batch, cfg.grad_clip_norm)
        loss = losses.pop("total")
        total, steps = total + loss, steps + 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value
        if step % cfg.log_every_steps == 0:
            log.info("epoch %d step %d loss %.4f", epoch, step, loss)
            if parts.sink is not None:
                parts.sink.log({"train/step_loss": loss, "epoch": epoch,
                                **{f"train/step_{k}": v for k, v in losses.items()}},
                               step=global_step(parts, epoch, step))
    return total / max(steps, 1), {k: v / max(steps, 1) for k, v in sums.items()}


def global_step(parts: LoopParts, epoch: int, step: int) -> int:
    """Steps since the start of training (the sink's x axis); loaders have a fixed length per epoch."""
    return epoch * len(parts.train_loader) + step


def send_epoch_metrics(sink: MetricSink | None, row: dict[str, float], step: int) -> None:
    """Send one history row to the sink at `step` (end of the epoch): train loss under train/, metrics under val/."""
    if sink is None:
        return
    metrics = {"epoch": row["epoch"], "train/epoch_loss": row["train_loss"]}
    metrics.update({f"val/{k}": v for k, v in row.items() if k not in ("epoch", "train_loss")})
    sink.log(metrics, step=step)


def optimisation_step(model: nn.Module, parts: LoopParts, batch: Any, grad_clip_norm: float) -> dict[str, float]:
    """Forward, backward, gradient clipping, optimiser step; returns every scalar of the loss dict."""
    parts.optimizer.zero_grad(set_to_none=True)
    losses = parts.train_step(model, batch)
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip_norm)
    parts.optimizer.step()
    return {k: float(v.detach()) for k, v in losses.items() if torch.is_tensor(v) and v.numel() == 1}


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
