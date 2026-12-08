"""
official_forward.py

Runs one frame through the official perception path (processor + VLM + BEV head) for any
of our formats, without editing official code:

- `FrameAdapter` presents a Stage1Sample with the attributes the official
  PerceptionProcessor reads from its PerceptionFrame (content, image(), img_metas()).
- `forward_with_grad` calls the undecorated body of QwenDrivePerception.infer
  (`infer.__wrapped__`, the function under @torch.no_grad()) so gradients reach the head;
  the outputs we need are read by the QueryTap hooks (extract_queries.py), not from infer's
  NumPy return value. The frozen VLM builds no autograd graph because none of its inputs or
  parameters require gradients.

Inputs : PerceptionBundle, Stage1Sample, QwenDriveConfig
Outputs: official head output dict (through the tap)
Used by: train_stage1.py, train_stage1b.py, caching/run_perception_cache.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.dataset import Stage1Sample
from ptw_risk.perception.extract_queries import QueryTap
from ptw_risk.perception.img_metas import build_img_metas, prompt_content


class FrameAdapter:
    """Duck-typed stand-in for qwen_drive_perception.dataset.PerceptionFrame."""

    def __init__(self, sample: Stage1Sample, cfg: QwenDriveConfig) -> None:
        self.sample = sample
        self.cfg = cfg
        self.token = sample.sample_token
        self.cam_order = [v.name for v in sample.views]
        self.content = prompt_content(self.cam_order, [v.tag for v in sample.views])

    def image(self, cam: str) -> Any:
        """PIL RGB image of one view (the processor resizes it)."""
        from PIL import Image

        view = next(v for v in self.sample.views if v.name == cam)
        return Image.open(view.image_path).convert("RGB")

    def img_metas(self, image_size: Any = None, image_grid: Any = None) -> dict:
        """Our img_metas (ego = official lidar frame, routed cameras attached)."""
        return build_img_metas(self.token, self.cam_order, [v.camera for v in self.sample.views], self.cfg)


def frame_inputs(bundle: Any, sample: Stage1Sample, cfg: QwenDriveConfig, device: str) -> tuple[dict, dict]:
    """Processor inputs (input_ids, pixel_values, image_grid_thw) and img_metas of a sample."""
    return bundle.processor(FrameAdapter(sample, cfg), device=device)


def forward_with_grad(bundle: Any, sample: Stage1Sample, tap: QueryTap, cfg: QwenDriveConfig) -> dict:
    """
    One training forward pass; returns the head output dict captured by the tap.

    Returns:
        {"all_cls_scores" [L, 1, Q, C + A], "all_bbox_preds" [L, 1, Q, 10], "seg_preds" [1, M, 200, 400], ...}
    """
    inputs, img_metas = frame_inputs(bundle, sample, cfg, cfg.device)
    tap.captured.clear()
    type(bundle.model).infer.__wrapped__(bundle.model, inputs, img_metas)
    return tap.captured["head"]
