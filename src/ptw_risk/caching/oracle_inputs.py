"""
oracle_inputs.py

Ground-truth ("oracle") stand-ins for the perception and matching caches, so Stage 2 can build
graphs from the true agents instead of detections. Isolates Stage 3 from perception quality:
the same graph builder, edge rules and label transfer run unchanged.

Per sample, every non-ego agent inside the detection range becomes one "query":
- boxes: centre, size, heading and velocity in the level ego frame (records.BOX_* layout);
- class_logits: +`class_logit` on the agent's fine class, -`class_logit` elsewhere (so both
  sigmoid and softmax activations give ~one-hot probabilities); conf 1;
- queries: zeros (no learned appearance feature exists for ground truth);
- map_probs: one-hot of the exported BEV map raster (maps/bev/<sample>.png), zeros if absent.
Matching: track id = scene instance index (perfect tracking), gt_token = the instance token.

Inputs : agent_state rows of ONE scene, EgoInputs per sample, fine class names, data_root
Outputs: FrameQueries list and matching dicts aligned with the samples
Used by: caching/stage2.py (oracle mode), scripts/build_cache.py --oracle
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptw_risk.caching.gt_inputs import instance_index
from ptw_risk.common.geometry.frames import global_to_ego
from ptw_risk.common.io.mask_io import read_mask
from ptw_risk.common.records import BOX_DIM, FrameQueries
from ptw_risk.graphs.ego_node import EgoInputs

ORACLE_MODEL_VERSION = "oracle_gt"


def wrap_angle(rad: np.ndarray) -> np.ndarray:
    """Angles wrapped to (-pi, pi]."""
    return np.arctan2(np.sin(rad), np.cos(rad))


def oracle_boxes(rows: pd.DataFrame, ego: EgoInputs) -> np.ndarray:
    """
    [G, 10] boxes of agent rows in the ego frame: x, y, z, w, l, h, sin, cos, vx, vy.
    """
    pose = ego.pose_global_from_ego
    xyz = global_to_ego(pose, rows[["x_m", "y_m", "z_m"]].to_numpy(float).reshape(-1, 3))
    ego_yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
    yaw = wrap_angle(rows["yaw_rad"].to_numpy(float) - ego_yaw)
    vel = rows[["vx_mps", "vy_mps"]].to_numpy(float).reshape(-1, 2) @ pose[:2, :2]  # R^T v, row form
    boxes = np.zeros((len(rows), BOX_DIM), np.float32)
    boxes[:, 0:3] = xyz
    boxes[:, 3:6] = rows[["w_m", "l_m", "h_m"]].to_numpy(float)
    boxes[:, 6], boxes[:, 7] = np.sin(yaw), np.cos(yaw)
    boxes[:, 8:10] = vel
    return boxes


def oracle_map_probs(data_root: Path, map_subdir: str, sample_token: str, n_classes: int,
                     shape: tuple[int, int]) -> np.ndarray:
    """[M, H, W] one-hot BEV map of a sample from the exported raster (zeros when missing)."""
    path = Path(data_root) / map_subdir / f"{sample_token}.png"
    out = np.zeros((n_classes, *shape), np.float32)
    if path.exists():
        labels = read_mask(path).astype(np.int64)
        for k in range(n_classes):
            out[k] = labels == k
    return out


def oracle_scene(agent_state: pd.DataFrame, egos: list[EgoInputs], class_names: list[str], *,
                 data_root: Path, map_subdir: str, map_shape: tuple[int, int], n_map_classes: int,
                 query_dim: int, range_m: float, class_logit: float = 10.0) -> tuple[list[FrameQueries], list[dict]]:
    """
    Oracle FrameQueries and matching dicts of one scene.

    Args:
        agent_state:   agent_state rows of the scene.
        egos:          EgoInputs per sample, time order.
        class_names:   fine classes in index order (dataset/categories.yaml).
        data_root:     paths.data_root (for map rasters).
        map_subdir:    raster folder under data_root (perception data.map_subdir).
        map_shape:     raster [rows, cols].
        n_map_classes: number of BEV map classes.
        query_dim:     width of the (zero) query vectors, as the perception cache.
        range_m:       keep agents with |x|, |y| <= range_m in the ego frame (detection range).
        class_logit:   logit magnitude: +class_logit on the true class, -class_logit elsewhere.

    Returns:
        (frames, matches), aligned with `egos`.
    """
    index = instance_index(agent_state)
    class_of = {name: k for k, name in enumerate(class_names)}
    others = agent_state[~agent_state["is_ego"].astype(bool) & agent_state["category"].isin(class_of)]
    by_sample = dict(tuple(others.groupby("sample_token")))
    frames, matches = [], []
    for ego in egos:
        rows = by_sample.get(ego.sample_token, others.iloc[:0])
        boxes = oracle_boxes(rows, ego)
        keep = (np.abs(boxes[:, 0]) <= range_m) & (np.abs(boxes[:, 1]) <= range_m)
        rows, boxes = rows[keep], boxes[keep]
        logits = np.full((len(rows), len(class_names)), -class_logit, np.float32)
        logits[np.arange(len(rows)), [class_of[c] for c in rows["category"]]] = class_logit
        frames.append(FrameQueries(
            sample_token=ego.sample_token,
            queries=np.zeros((len(rows), query_dim), np.float32),
            boxes=boxes,
            class_logits=logits,
            conf=np.ones(len(rows), np.float32),
            map_probs=oracle_map_probs(data_root, map_subdir, ego.sample_token, n_map_classes, map_shape),
        ))
        tokens = rows["instance_token"].to_numpy(object)
        matches.append({"track_id": np.array([index[t] for t in tokens], int),
                        "coco_class": np.full(len(rows), -1),
                        "iou": np.ones(len(rows), np.float32),
                        "gt_token": tokens})
    return frames, matches
