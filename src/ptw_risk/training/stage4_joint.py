"""
stage4_joint.py

Stage 4 (optional, ablation only; spec §16): joint fine-tuning of the detection decoder
(+ BEV transformer), GNN and heads on live perception with small learning rates; the vision
encoder and VLM stay frozen.

This module is deliberately thin: the perception side is supplied by a *perception adapter*
(built in perception/) so that this file does not depend on Qwen-Drive internals:

    adapter(batch) -> (graph_batch, detection_loss)

where graph_batch follows the spec §13.4 contract and was built differentiably from the
current detection decoder outputs. The joint module must expose the perception model as
`perception` and the risk model as `risk`, matching the prefixes in stage4.yaml.

Inputs : JointModule, Stage4Config, adapter callable, raw-sample loaders
Outputs: <paths.runs_root>/<run_name>/ checkpoints and history
Used by: scripts/train_risk.py (stage 4 mode)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import Tensor, nn

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.seeding import seed_everything
from ptw_risk.model.losses import RiskLoss
from ptw_risk.training.config_schema import Stage4Config
from ptw_risk.training.freeze import apply_freeze
from ptw_risk.training.loop import FitResult, LoopParts, fit
from ptw_risk.training.optim import make_adamw
from ptw_risk.training.stage3_train import make_evaluator, resolve_device

log = get_logger(__name__)

PerceptionAdapter = Callable[[object], tuple[object, Tensor]]


class JointModule(nn.Module):
    """Perception model + risk model + risk loss; parameter names start with perception. / risk. / loss."""

    def __init__(self, perception: nn.Module, risk: nn.Module, loss: RiskLoss) -> None:
        super().__init__()
        self.perception, self.risk, self.loss = perception, risk, loss


def make_joint_step(adapter: PerceptionAdapter, det_loss_weight: float, device: torch.device):
    """train_step(module, batch): risk losses on adapter graphs + weighted detection loss."""
    def train_step(module: JointModule, batch) -> dict[str, Tensor]:
        graphs, det_loss = adapter(batch)
        graphs = graphs.to(device)
        losses = module.loss(module.risk(graphs), graphs)
        losses["detection"] = det_loss
        losses["total"] = losses["total"] + det_loss_weight * det_loss
        return losses
    return train_step


def make_joint_evaluator(adapter: PerceptionAdapter, device: torch.device):
    """Validation through the adapter: graphs are rebuilt from live perception, then scored."""
    evaluate_graphs = make_evaluator(device)

    def evaluate(module: JointModule, loader: Iterable) -> dict[str, float]:
        graph_batches = [adapter(batch)[0] for batch in loader]
        return evaluate_graphs(module, graph_batches)
    return evaluate


def run_stage4(module: JointModule, adapter: PerceptionAdapter, loaders: tuple[Iterable, Iterable],
               cfg: Stage4Config, paths: PathsConfig) -> FitResult:
    """
    Freeze per config, build the lr groups and run the generic loop.

    Args:
        module:  JointModule (risk weights already initialised from Stage 3).
        adapter: perception adapter (see module docstring).
        loaders: (train, val) iterables of raw perception batches.
        cfg:     Stage 4 config.
        paths:   project paths.
    """
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(paths.runs_root) / cfg.run_name
    write_run_config({"stage4": cfg}, out_dir)
    apply_freeze(module, cfg.trainable_prefixes)
    module.to(device)
    parts = LoopParts(make_adamw(module, cfg.lr_groups), loaders[0], loaders[1],
                      make_joint_step(adapter, cfg.det_loss_weight, device), make_joint_evaluator(adapter, device))
    return fit(module, parts, cfg.loop, out_dir)
