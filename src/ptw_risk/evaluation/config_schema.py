"""
config_schema.py

Typed configs for evaluation: configs/eval/metrics.yaml and configs/eval/benchmark.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: evaluation/
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class DetectionMetricConfig:
    """nuScenes-style centre-distance AP settings."""

    dist_thresholds_m: list[float]
    min_recall: float
    min_precision: float
    recall_grid_points: int


@dataclass(frozen=True)
class DirectionConfig:
    """Recall-vs-azimuth settings."""

    num_bins: int
    dist_threshold_m: float


@dataclass(frozen=True)
class TrackingMetricConfig:
    """MOT metric settings."""

    min_iou: float


@dataclass(frozen=True)
class GraphRecallConfig:
    """Graph recall settings."""

    directed: bool


@dataclass(frozen=True)
class RiskMetricConfig:
    """Risk metric settings."""

    fixed_precisions: list[float]
    near_ego_radii_m: tuple[float, ...] = (10.0, 20.0)  # ego-centred pair slices (evaluation/ego_risk.py)


@dataclass(frozen=True)
class EgoMetricConfig:
    """Ego metric settings (spec §19.4)."""

    mask_overlap_frac: float
    ego_radius_m: float
    near_ego_radius_m: float
    match_dist_m: float


@dataclass(frozen=True)
class ComputeConfig:
    """Visual-token and timing settings."""

    patch_px: int
    spatial_merge: int
    warmup_runs: int
    timed_runs: int


@dataclass(frozen=True)
class MetricsConfig:
    """configs/eval/metrics.yaml."""

    detection: DetectionMetricConfig
    direction: DirectionConfig
    tracking: TrackingMetricConfig
    graph_recall: GraphRecallConfig
    risk: RiskMetricConfig
    ego: EgoMetricConfig
    compute: ComputeConfig


@dataclass(frozen=True)
class BenchmarkEntry:
    """One format x condition to evaluate."""

    format: str
    condition: str
    model_ver: str
    run_name: str


@dataclass(frozen=True)
class BenchmarkConfig:
    """configs/eval/benchmark.yaml."""

    split: str
    splits_file: str
    scenario_types_file: str
    edge_rule: str
    batch_size: int
    device: str
    report_dir: str
    entries: list[BenchmarkEntry]


def load_metrics_config(path: str = "eval/metrics.yaml") -> MetricsConfig:
    """Load the metric settings."""
    return load_config(path, MetricsConfig)


def load_benchmark_config(path: str = "eval/benchmark.yaml") -> BenchmarkConfig:
    """Load the benchmark definition."""
    return load_config(path, BenchmarkConfig)
