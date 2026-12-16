"""
inference.py

Frozen-perception entry point for Stage 2 caching (spec §14):
`extract_sample_queries(format_name, scene_name, sample_token) -> FrameQueries`
(the name caching/adapters.py imports).

One InferenceContext per format is built on first use (model + Stage 1 checkpoint +
tables + view provider) and kept for the following calls.

Inputs : format name, scene name, sample token
Outputs: FrameQueries (common/records.py), ego frame
Used by: caching/adapters.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ptw_risk.common.config import load_paths
from ptw_risk.common.dataset_config import load_bev_map, load_categories
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import BOX_DIM, FrameQueries
from ptw_risk.perception.config_schema import QwenDriveConfig, load_qwen_drive_config
from ptw_risk.perception.dataset import Stage1Sample, load_tables
from ptw_risk.perception.extract_queries import QueryTap, extract_frame_queries, install_query_tap
from ptw_risk.perception.format_views import ViewProvider, make_carla_view_provider
from ptw_risk.perception.losses import DetTargets

log = get_logger(__name__)


@dataclass
class InferenceContext:
    """Everything needed to run the frozen model on any sample of one format."""

    bundle: Any
    tap: QueryTap
    provider: ViewProvider
    cfg: QwenDriveConfig
    num_classes: int
    map_classes: list[str]
    llm_projection: Any = None  # [C, K] fixed projection, built on the first frame (llm_node_features.py)


_CONTEXTS: dict[str, InferenceContext] = {}


def empty_targets(num_attributes: int) -> DetTargets:
    """Targets placeholder for inference samples."""
    return DetTargets(torch.zeros(0, BOX_DIM), torch.zeros(0, dtype=torch.long), torch.zeros(0, num_attributes),
                      torch.zeros(0, dtype=torch.bool))


def load_stage1_weights(model: Any, path: Path, allow_missing: bool) -> None:
    """
    Load the Stage 1 checkpoint of a format into `model`.

    A missing file is an error unless `allow_missing` (qwen_drive.yaml
    data.allow_missing_stage1, smoke tests): then the model runs zero-shot and we warn.
    """
    from ptw_risk.training.checkpoints import load_checkpoint

    if Path(path).exists():
        load_checkpoint(path, model)
        return
    if not allow_missing:
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {path} (train it, or set "
                                "data.allow_missing_stage1 in perception/qwen_drive.yaml for a smoke test)")
    log.warning("Stage 1 checkpoint %s missing: running zero-shot (smoke test only)", path)


def build_inference_context(format_name: str) -> InferenceContext:
    """Load model, Stage 1 weights of the format, tables and view provider."""
    from ptw_risk.formats.virtual_sensors import load_views
    from ptw_risk.perception.load_model import load_perception
    from ptw_risk.perception.run_stage1 import stage1_checkpoint_path

    paths, cfg = load_paths(), load_qwen_drive_config()
    classes = load_categories().names()
    views = load_views(format_name, cfg.data.condition)
    bundle = load_perception(paths, cfg, classes, (views[0].width_px, views[0].height_px))
    load_stage1_weights(bundle.model, stage1_checkpoint_path(paths, cfg, format_name), cfg.data.allow_missing_stage1)
    bundle.model.eval()
    tables = load_tables(Path(paths.data_root) / cfg.data.carla_tables_subdir)
    provider = make_carla_view_provider(tables, views, paths.data_root, cfg.data, cfg.processor_max_pixels)
    return InferenceContext(bundle, install_query_tap(bundle.model, cfg), provider, cfg, len(classes),
                            load_bev_map().classes)


def context_for(format_name: str) -> InferenceContext:
    """Cached InferenceContext of a format."""
    if format_name not in _CONTEXTS:
        _CONTEXTS[format_name] = build_inference_context(format_name)
    return _CONTEXTS[format_name]


def extract_sample_queries(format_name: str, scene_name: str, sample_token: str) -> FrameQueries:
    """
    Run the frozen perception model on one sample and return its FrameQueries.

    Args:
        format_name: nuscenes6 | cube4 | wide4 | equirect.
        scene_name: scene of the sample (logged only; the token is unique).
        sample_token: dataset sample token.
    """
    from ptw_risk.perception.official_forward import frame_inputs

    ctx = context_for(format_name)
    sample = Stage1Sample(sample_token, "carla", ctx.provider(sample_token), empty_targets(len(ctx.cfg.attribute_names)),
                          None)
    inputs, img_metas = frame_inputs(ctx.bundle, sample, ctx.cfg, ctx.cfg.device)
    log.debug("perception %s / %s / %s", format_name, scene_name, sample_token)
    frame = extract_frame_queries(lambda: ctx.bundle.model.infer(inputs, img_metas), ctx.tap, sample_token,
                                  ctx.num_classes, ctx.map_classes, ctx.cfg)
    grid = ctx.tap.captured.get("llm")
    if grid is not None:
        from ptw_risk.perception.llm_node_features import fixed_projection, pool_llm_features

        if grid.dim() == 5:  # [B, N, h, w, C]
            grid = grid[0]
        if ctx.llm_projection is None:
            ctx.llm_projection = fixed_projection(grid.shape[-1], ctx.cfg.llm_node_feat_dim, ctx.cfg.llm_node_seed)
        frame.llm_feats = pool_llm_features(frame.boxes, [v.camera for v in sample.views], grid,
                                            ctx.llm_projection, ctx.cfg.llm_node_pool_half)
    return frame
