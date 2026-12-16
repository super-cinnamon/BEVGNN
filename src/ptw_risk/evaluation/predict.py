"""
predict.py

Runs the risk model over graph batches and flattens its outputs into prediction tables
used by the metric files:

- pairs : one row per labelled edge: sample_token, sender_gt, receiver_gt, score, label,
          sender_ego / receiver_ego (bool) and sender_dist_m / receiver_dist_m (node distance
          from the ego, graph positions) for the ego-centred slices (evaluation/ego_risk.py)
- scenes: one row per graph:         scene_token, sample_token, score, label, culprit_gt

Scores are sigmoid probabilities. Edges with label -1 are dropped.

Inputs : RiskModel, iterable of PyG batches, torch device
Outputs: PredictionTables (two DataFrames)
Used by: training/stage3_train.py, evaluation/benchmark_report.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
import torch
from torch import nn

from ptw_risk.model.risk_model import batch_vector


@dataclass
class PredictionTables:
    """Flat pair-level and scene-level predictions."""

    pairs: pd.DataFrame
    scenes: pd.DataFrame


def as_list(value, num_graphs: int) -> list:
    """Per-graph string attributes come back as a list in batches and a str for single graphs."""
    return list(value) if isinstance(value, (list, tuple)) else [value] * num_graphs


def pair_rows(batch, outputs: dict) -> pd.DataFrame:
    """Pair rows of one batch (labelled edges only)."""
    sender, receiver = batch.edge_index.cpu()
    labels = batch.y_pair.cpu()
    keep = labels >= 0
    graph_of_edge = batch_vector(batch)[0].cpu()[receiver]
    samples = as_list(batch.sample_token, batch_vector(batch)[1])
    is_ego = batch.is_ego.cpu().bool()
    dist = torch.linalg.norm(batch.pos.cpu().float(), dim=-1)
    return pd.DataFrame({
        "sample_token": [samples[g] for g in graph_of_edge[keep].tolist()],
        "sender_gt": batch.gt_instance.cpu()[sender][keep].numpy(),
        "receiver_gt": batch.gt_instance.cpu()[receiver][keep].numpy(),
        "score": torch.sigmoid(outputs["pair_logits"].cpu()[keep]).numpy(),
        "label": labels[keep].numpy().astype(int),
        "sender_ego": is_ego[sender][keep].numpy(),
        "receiver_ego": is_ego[receiver][keep].numpy(),
        "sender_dist_m": dist[sender][keep].numpy(),
        "receiver_dist_m": dist[receiver][keep].numpy(),
    })


def scene_rows(batch, outputs: dict) -> pd.DataFrame:
    """Scene rows of one batch; culprit mapped to its ground-truth instance (-1 if none)."""
    num_graphs = batch_vector(batch)[1]
    culprit = outputs["culprit"].cpu()
    gt = batch.gt_instance.cpu()
    culprit_gt = torch.where(culprit >= 0, gt[culprit.clamp(min=0)], torch.full_like(culprit, -1))
    return pd.DataFrame({
        "scene_token": as_list(batch.scene_token, num_graphs),
        "sample_token": as_list(batch.sample_token, num_graphs),
        "score": torch.sigmoid(outputs["scene_logit"].cpu()).numpy(),
        "label": batch.y_scene.cpu().view(-1).numpy().astype(int),
        "culprit_gt": culprit_gt.numpy(),
    })


def predict_risk(model: nn.Module, loader: Iterable, device: torch.device) -> PredictionTables:
    """
    Run the model in eval mode and collect pair and scene rows.

    Args:
        model:  RiskModel.
        loader: iterable of PyG batches.
        device: where to run.
    """
    model.eval()
    pairs, scenes = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            pairs.append(pair_rows(batch, outputs))
            scenes.append(scene_rows(batch, outputs))
    return PredictionTables(concat_or_empty(pairs), concat_or_empty(scenes))


def concat_or_empty(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate DataFrames, or return an empty one."""
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
