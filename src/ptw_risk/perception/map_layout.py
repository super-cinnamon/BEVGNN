"""
map_layout.py

Converts BEV map rasters between the official Qwen-Drive map head and our raster
(configs/dataset/bev_map.yaml, common/geometry/bev_grid.py).

Official seg_preds [.., M, 200, 400]: rows = y ascending (-15 -> 15 m), cols = x ascending
(-30 -> 30 m) (heads.BevFeatureSlicer builds meshgrid(norm_y, norm_x)), classes in
official_map_classes order.
Ours [.., M, 400, 200]: rows = x descending (forward at the top), cols = y descending (left
on the left), classes in dataset/bev_map.yaml order.
The spatial conversion (transpose, then flip both axes) is its own inverse.
# VERIFY (spec §22): confirm the official raster orientation on a demo frame (M4).

Inputs : map tensors [..., H, W], class-index maps
Outputs: re-oriented / re-ordered tensors
Used by: extract_queries.py, losses.py, dataset.py
"""
from __future__ import annotations

import torch
from torch import Tensor


def swap_raster_layout(raster: Tensor) -> Tensor:
    """
    Official <-> ours spatial layout of the last two axes (involution).

    Args:
        raster: [..., H, W].

    Returns:
        [..., W, H] with both axes reversed.
    """
    return raster.transpose(-1, -2).flip(-1, -2)


def official_to_ours_class_order(official_classes: list[str], ours_classes: list[str],
                                 official_to_ours_name: dict[str, str]) -> list[int]:
    """
    Index into the official channels for each of our classes.

    Returns:
        [M_ours] list: our class k reads official channel result[k].
    """
    ours_to_official_name = {v: k for k, v in official_to_ours_name.items()}
    return [official_classes.index(ours_to_official_name[name]) for name in ours_classes]


def official_probs_to_ours(seg_probs: Tensor, channel_index: list[int]) -> Tensor:
    """
    Official map probabilities [..., M, 200, 400] -> ours [..., M, 400, 200].

    Args:
        seg_probs: official layout probabilities.
        channel_index: from `official_to_ours_class_order`.
    """
    return swap_raster_layout(seg_probs[..., channel_index, :, :])


def our_labels_to_official(labels: Tensor, channel_index: list[int], ignore_index: int) -> Tensor:
    """
    Our class-index raster [..., 400, 200] -> official label raster [..., 200, 400].

    Args:
        labels: long tensor of our class indices (or ignore_index).
        channel_index: from `official_to_ours_class_order` (ours k -> official channel).
        ignore_index: label value left unchanged (cells without valid map data).
    """
    lookup = torch.as_tensor(channel_index, dtype=torch.long, device=labels.device)
    valid = labels != ignore_index
    mapped = torch.where(valid, lookup[labels.clamp_min(0)], labels)
    return swap_raster_layout(mapped)
