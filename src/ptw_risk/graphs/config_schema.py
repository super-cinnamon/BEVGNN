"""
config_schema.py

Typed schemas of configs/graph/builder.yaml and configs/graph/features.yaml (spec §13).

Inputs : the two YAML files
Outputs: BuilderConfig, FeaturesConfig
Used by: every module of graphs/, caching/run_graph_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ptw_risk.common.config import load_config

EdgeRule = Literal["radius", "knn", "future_closeness", "all"]


@dataclass(frozen=True)
class BuilderConfig:
    """Which pairs of agents get an edge (spec §3.3, §13.3)."""

    edge_rule: EdgeRule
    radius_m: float
    knn_k: int
    close_now_m: float
    close_future_m: float
    all_pairs_max_m: float
    confidence_floor: float
    directed: bool
    # Detection filters and ego edges (off with the defaults):
    far_confidence_floor: float | None = None  # floor beyond near_radius_m (confidence_floor applies inside)
    near_radius_m: float = 20.0                # where the near / far floors switch, metres from the ego
    range_edge_m: float | None = None          # drop detections with max(|x|, |y|) >= this (boxes stuck at the range edge)
    ego_edge_radius_m: float | None = None     # also connect the ego with every agent within this, both ways


@dataclass(frozen=True)
class NormConfig:
    """Node-state normalisation constants (spec §13.1)."""

    pos_m: float
    vel_mps: float
    width_m: float
    length_m: float


@dataclass(frozen=True)
class KalmanConfig:
    """Constant-velocity Kalman filter for track velocities (track_velocity.py)."""

    dt_s: float
    accel_noise_mps2: float
    meas_noise_m: float
    init_vel_std_mps: float
    min_observations: int


@dataclass(frozen=True)
class FeaturesConfig:
    """Node / edge feature settings (configs/graph/features.yaml)."""

    horizon_s: float
    history_len: int
    query_dim: int
    use_query_vectors: bool
    class_prob_activation: Literal["sigmoid", "softmax"]
    normalise_edges: bool
    eps: float
    ego_track_id: int
    norm: NormConfig
    kalman: KalmanConfig
    use_ego_dynamics: bool = False  # append the rider signals (ego_node.py) to node cards
    use_llm_features: bool = False  # append pooled language-model features (perception/llm_node_features.py)
    llm_feat_dim: int = 128         # their size K (perception/qwen_drive.yaml llm_node_feat_dim)


def load_builder_config(path: str = "graph/builder.yaml") -> BuilderConfig:
    """Load configs/graph/builder.yaml."""
    return load_config(path, BuilderConfig)


def load_features_config(path: str = "graph/features.yaml") -> FeaturesConfig:
    """Load configs/graph/features.yaml."""
    return load_config(path, FeaturesConfig)
