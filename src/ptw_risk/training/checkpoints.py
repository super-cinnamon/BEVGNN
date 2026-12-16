"""
checkpoints.py

Save and load training checkpoints (model, optimiser, epoch, metrics).

Inputs : paths, modules, optimisers
Outputs: .pt files / restored state
Used by: training/loop.py, perception/train_stage1.py, evaluation/benchmark_report.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def save_checkpoint(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer | None,
                    epoch: int, metrics: dict[str, float]) -> None:
    """
    Write a checkpoint.

    Args:
        path:      output .pt file (parents created).
        model:     module whose state_dict is saved.
        optimizer: optimiser (or None).
        epoch:     last finished epoch (0-based).
        metrics:   validation metrics at that epoch.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "epoch": epoch, "metrics": dict(metrics),
             "optimizer": optimizer.state_dict() if optimizer is not None else None}
    # Unlink first: a kept copy may be a hard link to this file (perception/run_stage1.py
    # publish_checkpoint), and writing in place would overwrite it too.
    Path(path).unlink(missing_ok=True)
    torch.save(state, path)
    log.info("saved checkpoint %s (epoch %d)", path, epoch)


def load_checkpoint(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    """
    Restore a checkpoint into `model` (and `optimizer` if given).

    Returns:
        {"epoch": int, "metrics": dict}.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    log.info("loaded checkpoint %s (epoch %d)", path, state["epoch"])
    return {"epoch": state["epoch"], "metrics": state["metrics"]}
