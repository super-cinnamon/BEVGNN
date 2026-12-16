"""
config_schema.py

Typed configs for training: configs/training/stage3.yaml and stage4.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: training/
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ptw_risk.common.config import load_config
from ptw_risk.training.optim import LrGroup


@dataclass(frozen=True)
class LoopConfig:
    """Generic epoch-loop settings (training/loop.py)."""

    max_epochs: int
    patience: int
    monitor: str
    mode: Literal["max", "min"]
    grad_clip_norm: float
    log_every_steps: int


@dataclass(frozen=True)
class AblationConfig:
    """Stage 3 ablation switches (spec §16)."""

    baseline: Literal["none", "no_edge", "categorical_edge"]
    with_query_vectors: bool
    query_slice: tuple[int, int]


@dataclass(frozen=True)
class OptimizerConfig:
    """AdamW settings."""

    lr: float
    weight_decay: float


@dataclass(frozen=True)
class Stage3Config:
    """configs/training/stage3.yaml."""

    run_name: str
    seed: int
    device: str
    format: str
    model_ver: str
    edge_rule: str
    splits_file: str
    train_split: str
    val_split: str
    data_fraction: float
    batch_size: int
    num_workers: int
    ablation: AblationConfig
    optimizer: OptimizerConfig
    loop: LoopConfig
    # Which pairs Stage 3 learns (pair loss) — the graph keeps every agent as context either way:
    # "all" every labelled edge; "ego_ring" edges touching the ego plus edges whose two agents are
    # both within pair_scope_radius_m of the ego (the ring the ego-centred builder links to the ego).
    # Validation reports the same slice as val_ego_ring_<R>m_pair_ap (evaluation/ego_risk.py).
    pair_scope: Literal["all", "ego_ring"] = "all"
    pair_scope_radius_m: float = 20.0


@dataclass(frozen=True)
class Stage4Config:
    """configs/training/stage4.yaml."""

    run_name: str
    seed: int
    device: str
    init_risk_checkpoint: str
    trainable_prefixes: list[str]
    lr_groups: list[LrGroup]
    det_loss_weight: float
    loop: LoopConfig


def load_stage3_config(path: str = "training/stage3.yaml") -> Stage3Config:
    """Load the Stage 3 config."""
    return load_config(path, Stage3Config)


def load_stage4_config(path: str = "training/stage4.yaml") -> Stage4Config:
    """Load the Stage 4 config."""
    return load_config(path, Stage4Config)
