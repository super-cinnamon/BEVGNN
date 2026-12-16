"""
config_schema.py

Typed configs of the risk model: configs/model/gnn.yaml and configs/model/heads.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: model/, training/, evaluation/
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class HistoryConfig:
    """History encoder sizes."""

    mlp_hidden_dim: int
    gru_layers: int


@dataclass(frozen=True)
class CategoricalEdgesConfig:
    """roadscene2vec-style categorical edges (baseline)."""

    enabled: bool
    distance_bins_m: list[float]
    direction_sectors: int


@dataclass(frozen=True)
class GnnConfig:
    """configs/model/gnn.yaml."""

    hidden_dim: int
    history: HistoryConfig
    num_layers: int
    num_heads: int
    ffn_mult: int
    dropout: float
    leaky_relu_slope: float
    conf_bias_scale: float
    conf_eps: float
    message_passing: bool
    categorical_edges: CategoricalEdgesConfig


@dataclass(frozen=True)
class LossConfig:
    """Loss settings."""

    pair_loss: Literal["focal", "weighted_bce"]
    focal_alpha: float
    focal_gamma: float
    pos_weight: float
    uncertainty_weighting: bool
    init_log_var: float
    fixed_weights: dict[str, float]
    # Ego-centred pair weighting (1.0 = off): the pair loss is a weighted mean, an edge touching
    # the ego counts ego_pair_weight, an edge with both nodes within near_radius_m of the ego
    # counts near_pair_weight (the larger applies when both hold).
    ego_pair_weight: float = 1.0
    near_pair_weight: float = 1.0
    near_radius_m: float = 20.0


@dataclass(frozen=True)
class HeadsConfig:
    """configs/model/heads.yaml."""

    node_hidden_dim: int
    edge_hidden_dim: int
    no_edge_scene_logit: float
    loss: LossConfig
    separate_ego_head: bool = False  # edges touching the ego get their own pair head (risk_model.py)
    # Physics prior (physics_prior.py): which edges are scored as prior + bounded correction.
    physics_prior: Literal["none", "ego", "all"] = "none"
    prior_max_correction: float = 2.0  # c: the learned part moves the logit by at most c
    prior_horizon_s: float = 5.0       # closest-approach horizon (graph features horizon_s)


def load_gnn_config(path: str = "model/gnn.yaml") -> GnnConfig:
    """Load the GNN config and check head divisibility."""
    cfg = load_config(path, GnnConfig)
    if cfg.hidden_dim % cfg.num_heads != 0:
        raise ValueError(f"{path}: hidden_dim {cfg.hidden_dim} not divisible by num_heads {cfg.num_heads}")
    return cfg


def load_heads_config(path: str = "model/heads.yaml") -> HeadsConfig:
    """Load the heads / loss config."""
    return load_config(path, HeadsConfig)
