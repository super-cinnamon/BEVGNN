"""
config_schema.py

Typed configs of the perception task: configs/perception/qwen_drive.yaml, stage1.yaml,
stage1b.yaml.

Inputs : YAML files (through common/config.py)
Outputs: frozen dataclasses
Used by: every module of perception/ and scripts/train_perception.py
"""
from __future__ import annotations

from dataclasses import dataclass

from ptw_risk.common.config import load_config


@dataclass(frozen=True)
class DepthConfig:
    """Depth-lift frustum: bins [min_m, max_m) every step_m, one column per pixel_stride."""

    min_m: float
    max_m: float
    step_m: float
    pixel_stride: int
    eps_m: float


@dataclass(frozen=True)
class DataLayoutConfig:
    """Where the wrapper finds tables, format images, maps and checkpoints."""

    carla_tables_subdir: str
    formats_subdir: str
    condition: str
    rig_channel: str
    map_subdir: str
    map_valid_subdir: str
    nuscenes_tables_subdir: str
    nuscenes_view_tags: dict[str, str]
    stage1_checkpoint: str
    # Smoke tests only: run Stage 2 inference without a Stage 1 checkpoint (class layer
    # initialised from the official rows, everything else official weights).
    allow_missing_stage1: bool = False
    # GT boxes of the CARLA tables with fewer visible pixels (sum over all faces of the
    # instance image, sample_annotation `visible_px`) are dropped from the Stage 1 targets:
    # fully occluded agents cannot be perceived. 0 keeps every box; nuScenes rows are unaffected.
    gt_min_visible_px: int = 1


@dataclass(frozen=True)
class QwenDriveConfig:
    """configs/perception/qwen_drive.yaml."""

    vlm_subdir: str
    perception_subdir: str
    dtype: str
    attn_implementation: str
    device: str
    img_metas_dataset_type: str
    input_width_px: int
    input_height_px: int
    processor_max_pixels: int
    num_queries: int
    num_decoder_layers: int
    query_dim: int
    official_det_classes: list[str]
    class_init_from: dict[str, str]
    attribute_names: list[str]
    new_logit_prior: float
    class_layer_parent: str
    class_layer_index: int
    num_classes_attrs: list[str]
    decoder_module: str
    head_module: str
    encoder_module: str
    view_transform_module: str
    occupancy_modules: list[str]
    official_map_classes: list[str]
    map_class_to_ours: dict[str, str]
    depth: DepthConfig
    data: DataLayoutConfig
    # Language-model features per query (perception/llm_node_features.py, docs/llm_graph_ideas.md):
    llm_feats_module: str = "bev_modeling"  # its forward receives img_llm_feats [N_cam, h, w, C]
    llm_node_feat_dim: int = 128             # K: size after the fixed random projection
    llm_node_pool_half: int = 1              # pooling window half-size in token cells (1 -> 3 x 3)
    llm_node_seed: int = 0                   # seed of the fixed projection


@dataclass(frozen=True)
class LrGroupConfig:
    """Parameters whose name starts with one of `prefixes` get this LR and weight decay."""

    prefixes: list[str]
    lr: float
    weight_decay: float


@dataclass(frozen=True)
class DetLossConfig:
    """Weights of the detection and map losses (spec §10.1)."""

    cls_weight: float
    box_l1_weight: float
    attr_weight: float
    focal_alpha: float
    focal_gamma: float
    code_weights: list[float]
    map_focal_weight: float
    map_lovasz_weight: float


@dataclass(frozen=True)
class Stage1Config:
    """configs/perception/stage1.yaml."""

    seed: int
    epochs: int
    batch_size: int
    num_workers: int
    keyframe_every: int
    nuscenes_ratio: float
    epoch_size: int
    grad_clip_norm: float
    early_stop_patience: int
    trainable_prefixes: list[str]
    lr_groups: list[LrGroupConfig]
    loss: DetLossConfig
    nuscenes_class_map: dict[str, str]
    # Scene split (in paths.data_root): Stage 1 trains on its "train" scenes; the in-run viz
    # scores viz_split. Cross-validation folds point these at cv<K>/fold<k>.json and "val".
    splits_file: str = "splits.json"
    viz_split: str = "test"


@dataclass(frozen=True)
class LoraConfig:
    """LoRA adapter settings for the VLM (Stage 1b)."""

    rank: int
    alpha: int
    dropout: float
    target_modules: list[str]


@dataclass(frozen=True)
class Stage1bConfig:
    """configs/perception/stage1b.yaml."""

    seed: int
    epochs: int
    batch_size: int
    num_workers: int
    keyframe_every: int
    nuscenes_ratio: float
    general_image_ratio: float
    epoch_size: int
    grad_clip_norm: float
    early_stop_patience: int
    head_lr: float
    vlm_lr_ratio: float
    weight_decay: float
    lora: LoraConfig
    head_prefixes: list[str]
    vlm_prefixes: list[str]


def load_qwen_drive_config(path: str = "perception/qwen_drive.yaml") -> QwenDriveConfig:
    """Load the wrapper config."""
    return load_config(path, QwenDriveConfig)


def load_stage1_config(path: str = "perception/stage1.yaml") -> Stage1Config:
    """Load the Stage 1 config."""
    return load_config(path, Stage1Config)


def load_stage1b_config(path: str = "perception/stage1b.yaml") -> Stage1bConfig:
    """Load the Stage 1b config."""
    return load_config(path, Stage1bConfig)
