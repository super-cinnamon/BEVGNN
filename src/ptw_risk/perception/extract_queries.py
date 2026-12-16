"""
extract_queries.py

Forward hooks that return, per frame, what the GNN pipeline needs from the perception
model (spec §10.2): query vectors [Q, d], boxes [Q, 10], class logits, confidence and map
probabilities, packed as common/records.FrameQueries.

Hooks (module paths from configs/perception/qwen_drive.yaml):
  - decoder_module output: (inter_states [L, Q, B, D], inter_references); the query vectors
    are the last layer's states, the same tensor the class / box branches read.
  - head_module output dict: all_cls_scores [L, B, Q, C + A], all_bbox_preds [L, B, Q, 10],
    seg_preds [B, M, 200, 400] (official layout, see map_layout.py).
  - llm_feats_module input (keyword img_llm_feats [N_cam, h, w, C]): the language model's
    hidden states at the image tokens, pooled per box by perception/llm_node_features.py.

Inputs : the perception model, one forward pass per frame
Outputs: FrameQueries (NumPy, ego frame)
Used by: caching/run_perception_cache.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ptw_risk.common.records import FrameQueries
from ptw_risk.perception.box_codec import official_to_ours
from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.map_layout import official_probs_to_ours, official_to_ours_class_order
from ptw_risk.perception.module_paths import get_module


@dataclass
class QueryTap:
    """
    Holds the hook handles and the last captured tensors.

    Attributes:
        captured: "states" [L, Q, B, D], "head" (official output dict) and "llm" (img_llm_feats,
                  when the llm_feats_module hook fires) of the last forward.
        handles:  torch hook handles (removed by `remove`).
        detach:   False during training, so losses can back-propagate through the head.
    """

    captured: dict[str, Any] = field(default_factory=dict)
    handles: list[Any] = field(default_factory=list)
    detach: bool = True

    def remove(self) -> None:
        """Detach every hook."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def install_query_tap(model: nn.Module, cfg: QwenDriveConfig, detach: bool = True) -> QueryTap:
    """
    Register forward hooks on the decoder and the head.

    Args:
        model: QwenDrivePerception (or a module with the configured paths).
        cfg:   wrapper config.
        detach: keep captured tensors out of the autograd graph (inference).

    Returns:
        QueryTap; call `tap.remove()` when done.
    """
    tap = QueryTap(detach=detach)

    def keep(tensor: Tensor) -> Tensor:
        return tensor.detach() if tap.detach else tensor

    def on_decoder(module: nn.Module, args: Any, output: Any) -> None:
        tap.captured["states"] = keep(output[0])

    def on_head(module: nn.Module, args: Any, output: Any) -> None:
        tap.captured["head"] = {k: keep(v) for k, v in output.items() if isinstance(v, Tensor)}

    tap.handles.append(get_module(model, cfg.decoder_module).register_forward_hook(on_decoder))
    tap.handles.append(get_module(model, cfg.head_module).register_forward_hook(on_head))

    def on_llm_feats(module: nn.Module, args: Any, kwargs: dict) -> None:
        feats = kwargs.get("img_llm_feats", args[1] if len(args) > 1 else None)
        if feats is not None:
            tap.captured["llm"] = feats.detach()

    try:
        llm_module = get_module(model, cfg.llm_feats_module)
    except (AttributeError, KeyError, IndexError, TypeError):  # model without that module: no LLM features
        llm_module = None
    if llm_module is not None:
        tap.handles.append(llm_module.register_forward_pre_hook(on_llm_feats, with_kwargs=True))
    return tap


def last_layer_queries(states: Tensor, batch_index: int) -> Tensor:
    """Query vectors [Q, D] of the last decoder layer from inter_states [L, Q, B, D]."""
    return states[-1, :, batch_index, :]


def build_frame_queries(sample_token: str, captured: dict[str, Any], num_classes: int,
                        map_class_names: list[str], cfg: QwenDriveConfig, batch_index: int = 0) -> FrameQueries:
    """
    Pack one frame's captured tensors as FrameQueries.

    Args:
        sample_token: dataset sample token.
        captured:     QueryTap.captured after a forward pass.
        num_classes:  C (fine classes; attribute logits are dropped here).
        map_class_names: our map classes (dataset/bev_map.yaml order).
        cfg: wrapper config.
        batch_index: frame within the batch.

    Returns:
        FrameQueries with queries [Q, D], boxes [Q, 10] (ego frame), class_logits [Q, C],
        conf [Q] = max sigmoid class score, map_probs [M, 400, 200].
    """
    head = captured["head"]
    logits = head["all_cls_scores"][-1, batch_index].float()  # [Q, C + A]
    class_logits = logits[:, :num_classes]
    boxes = official_to_ours(head["all_bbox_preds"][-1, batch_index].float())
    channel_index = official_to_ours_class_order(cfg.official_map_classes, map_class_names, cfg.map_class_to_ours)
    map_probs = official_probs_to_ours(head["seg_preds"][batch_index].float().softmax(dim=0), channel_index)
    return FrameQueries(
        sample_token=sample_token,
        queries=to_numpy(last_layer_queries(captured["states"], batch_index)),
        boxes=to_numpy(boxes),
        class_logits=to_numpy(class_logits),
        conf=to_numpy(class_logits.sigmoid().max(dim=-1).values),
        map_probs=to_numpy(map_probs),
    )


def to_numpy(tensor: Tensor) -> np.ndarray:
    """float32 NumPy copy of a tensor (on CPU)."""
    return tensor.detach().float().cpu().numpy()


@torch.no_grad()
def extract_frame_queries(run_forward: Any, tap: QueryTap, sample_token: str, num_classes: int,
                          map_class_names: list[str], cfg: QwenDriveConfig) -> FrameQueries:
    """
    Run one forward pass (any callable that drives the model) and return its FrameQueries.

    Args:
        run_forward: zero-argument callable performing the model forward for this frame.
        tap: installed QueryTap.
        sample_token, num_classes, map_class_names, cfg: see `build_frame_queries`.
    """
    tap.captured.clear()
    run_forward()
    if "states" not in tap.captured or "head" not in tap.captured:
        raise RuntimeError("query tap captured nothing: check decoder_module / head_module paths")
    return build_frame_queries(sample_token, tap.captured, num_classes, map_class_names, cfg)


def extract_sample_queries(format_name: str, scene_name: str, sample_token: str) -> FrameQueries:
    """
    Stage 2 entry point imported by caching/adapters.py; see perception/inference.py.

    Args:
        format_name, scene_name, sample_token: which sample to run, in which format.
    """
    from ptw_risk.perception.inference import extract_sample_queries as run_inference

    return run_inference(format_name, scene_name, sample_token)
