"""
train_stage1.py

Stage 1 (spec §16): trains the depth lift, BEV transformer, detection decoder (new class
layer) and map head on 2 Hz keyframes (CARLA + nuScenes mix), with the vision encoder and
VLM frozen. Run once per format with the same budget; stop when validation mAP plateaus.

Training utilities come from training/ (worker-shared API): freeze.apply_freeze,
optim.LrGroup / build_param_groups, checkpoints.save_checkpoint. They are imported inside
functions so perception/ does not depend on training/ at import time.

Inputs : PerceptionBundle, Stage1Dataset, Stage1Config, QwenDriveConfig
Outputs: checkpoints and run_config.yaml under the run directory
Used by: scripts/train_perception.py
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ptw_risk.common.experiment_log import MetricSink
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.perception.config_schema import (
    DetLossConfig,
    QwenDriveConfig,
    Stage1Config,
)
from ptw_risk.perception.dataset import Stage1Sample
from ptw_risk.perception.losses import detection_loss, map_loss, move_targets
from ptw_risk.perception.map_layout import our_labels_to_official

log = get_logger(__name__)

MAP_IGNORE_INDEX = -1  # cells without map data (maps/bev_valid), see export/bev_maps/validity.py


@dataclass
class LossContext:
    """What the loss needs besides predictions: class count, map channel order, weights."""

    num_classes: int
    map_channel_index: list[int]
    weights: DetLossConfig


def stage1_loss(head_out: dict, sample: Stage1Sample, ctx: LossContext) -> dict[str, Tensor]:
    """
    L_det (+ L_map when the sample has map labels) for one frame.

    Args:
        head_out: official head output for a batch of one frame.
        sample:   the frame (targets in the ego frame, optional map labels [400, 200]).
        ctx:      loss context.

    Returns:
        Loss dict with "total".
    """
    device = head_out["all_cls_scores"].device
    targets = move_targets(sample.targets, device)
    losses = detection_loss(head_out["all_cls_scores"][:, 0].float(), head_out["all_bbox_preds"][:, 0].float(),
                            targets, ctx.num_classes, ctx.weights)
    total = losses["det_total"]
    if sample.map_labels is not None:
        labels = torch.as_tensor(sample.map_labels, dtype=torch.long, device=device)
        official = our_labels_to_official(labels, ctx.map_channel_index, MAP_IGNORE_INDEX)[None]
        losses.update(map_loss(head_out["seg_preds"].float(), official, ctx.weights, MAP_IGNORE_INDEX))
        total = total + losses["map_total"]
    losses["total"] = total
    return losses


def optimisation_step(loss: Tensor, optimizer: torch.optim.Optimizer, params: list[nn.Parameter],
                      grad_clip_norm: float) -> float:
    """Backward, clip, step, zero; returns the loss value."""
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def build_optimizer(model: nn.Module, cfg: Stage1Config) -> torch.optim.Optimizer:
    """Freeze everything but the trainable prefixes, then AdamW over the configured LR groups."""
    from ptw_risk.training.freeze import apply_freeze
    from ptw_risk.training.optim import LrGroup, build_param_groups

    apply_freeze(model, cfg.trainable_prefixes)
    groups = [LrGroup(prefixes=g.prefixes, lr=g.lr, weight_decay=g.weight_decay) for g in cfg.lr_groups]
    return torch.optim.AdamW(build_param_groups(model, groups))


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters that require gradients."""
    return [p for p in model.parameters() if p.requires_grad]


def run_epoch(step_fn: Callable[[Stage1Sample], dict[str, Tensor]], dataset: Any, optimizer: torch.optim.Optimizer,
              params: list[nn.Parameter], grad_clip_norm: float,
              on_step: Callable[[int, dict[str, float]], None] | None = None) -> float:
    """
    One pass over the dataset with batch size 1 (the official head runs one frame at a time).

    Args:
        step_fn: sample -> loss dict with "total".
        dataset: Stage1Dataset (already `set_epoch`-ed).
        optimizer, params, grad_clip_norm: optimisation settings.
        on_step: optional (step index, scalar losses) callback, called after each step.

    Returns:
        Mean total loss.
    """
    total = 0.0
    for index in range(len(dataset)):
        losses = step_fn(dataset[index])
        scalars = {k: float(v.detach()) for k, v in losses.items() if k != "total"}
        value = optimisation_step(losses["total"], optimizer, params, grad_clip_norm)
        total += value
        if on_step is not None:
            on_step(index, {"total": value, **scalars})
    return total / max(len(dataset), 1)


@dataclass
class StepLossLogger:
    """run_epoch callback: sends the mean of each loss over every `every` steps to a sink."""

    sink: MetricSink
    step_offset: int
    every: int
    sums: dict[str, float] = field(default_factory=dict)
    count: int = 0

    def __call__(self, index: int, losses: dict[str, float]) -> None:
        """Accumulate one step; log and reset every `every` steps."""
        for key, value in losses.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
        self.count += 1
        if self.count == self.every:
            self.sink.log({f"train/{k}": v / self.count for k, v in self.sums.items()},
                          step=self.step_offset + index + 1)
            self.sums, self.count = {}, 0


@dataclass
class EarlyStopper:
    """Stops after `patience` epochs without improvement of a higher-is-better metric."""

    patience: int
    best: float = float("-inf")
    bad_epochs: int = 0

    def update(self, value: float) -> bool:
        """Record a validation value; True when training should stop."""
        if value > self.best:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def train_stage1(bundle: Any, dataset: Any, qcfg: QwenDriveConfig, cfg: Stage1Config, ctx: LossContext,
                 out_dir: Path, validate: Callable[[Any], float] | None = None,
                 sink: MetricSink | None = None, log_every: int = 50,
                 make_viz: Callable[[Any], Callable[[int], dict]] | None = None, resume: bool = False) -> Path:
    """
    Stage 1 training loop. With `resume`, a stage1_last.pt already in out_dir (model, optimiser,
    epoch) is loaded and training continues with the next epoch, so an interrupted run loses at
    most the epoch in progress.

    Args:
        bundle:   PerceptionBundle with the class layer already replaced.
        dataset:  Stage1Dataset of the chosen format.
        qcfg, cfg: wrapper and Stage 1 configs.
        ctx:      loss context.
        out_dir:  run directory (checkpoints written here).
        validate: optional bundle -> validation mAP (evaluation/detection.py); without it the
                  loop runs all epochs.
        sink:     optional metric sink (wandb): mean step losses every `log_every` steps
                  (train/<loss>) and per-epoch metrics (epoch/<metric>).
        log_every: steps between step-loss logs.
        make_viz: optional query tap -> (epoch -> dict of metrics / figures of the current
                  weights), e.g. perception/viz_logger.TrainingViz; logged with the sink at the
                  start (epoch -1, step 0) and with each epoch's metrics, in the same run.

    Returns:
        Path of the last checkpoint.
    """
    from ptw_risk.perception.extract_queries import install_query_tap
    from ptw_risk.perception.official_forward import forward_with_grad
    from ptw_risk.training.checkpoints import load_checkpoint, save_checkpoint

    optimizer = build_optimizer(bundle.model, cfg)
    params = trainable_parameters(bundle.model)
    tap = install_query_tap(bundle.model, qcfg, detach=False)
    stopper = EarlyStopper(cfg.early_stop_patience)
    path = Path(out_dir) / "stage1_last.pt"
    start = 0
    if resume and path.exists():
        start = load_checkpoint(path, bundle.model, optimizer)["epoch"] + 1
        log.info("resuming Stage 1 from %s at epoch %d of %d", path, start, cfg.epochs)
    viz = make_viz(tap) if make_viz is not None and sink is not None else None
    if viz is not None and start == 0:
        sink.log(viz(-1), step=0)
    for epoch in range(start, cfg.epochs):
        dataset.set_epoch(epoch)
        bundle.model.train()
        on_step = StepLossLogger(sink, epoch * len(dataset), log_every) if sink is not None else None
        mean_loss = run_epoch(lambda s: stage1_loss(forward_with_grad(bundle, s, tap, qcfg), s, ctx),
                              dataset, optimizer, params, cfg.grad_clip_norm, on_step)
        metrics = {"train_loss": mean_loss}
        if validate is not None:
            metrics["val_map"] = validate(bundle)
        save_checkpoint(path, bundle.model, optimizer, epoch, metrics)
        log.info("stage1 epoch %d: %s", epoch, metrics)
        if sink is not None:
            figures = viz(epoch) if viz is not None else {}
            sink.log({"epoch": epoch, **{f"epoch/{k}": v for k, v in metrics.items()}, **figures},
                     step=(epoch + 1) * len(dataset))
        if validate is not None and stopper.update(metrics["val_map"]):
            log.info("validation mAP plateaued; stopping after epoch %d", epoch)
            break
    tap.remove()
    return path
