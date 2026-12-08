"""
losses.py

Detection and map losses for Stage 1 (spec §10.1). The official repository ships inference
code only (no matcher, no losses), so we implement the recipe of the technical report:

  L_det = sum over decoder layers (2 * focal + 0.75 * L1), Hungarian matching
          (cost = focal class cost + weighted L1 box cost, as in BEVFormer's HungarianAssigner3D)
  L_map = 100 * focal + Lovasz-softmax
  occupancy loss: disabled.

Ego is never a target (spec §19.3): ego rows are removed from the ground truth before
matching, so a query predicting the ego stays unmatched and is pushed to "no object".

Inputs : decoder outputs [L, Q, C + A] / [L, Q, 10], DetTargets, map logits and labels
Outputs: scalar losses (dict)
Used by: train_stage1.py, train_stage1b.py
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from ptw_risk.perception.box_codec import ours_to_official
from ptw_risk.perception.config_schema import DetLossConfig

EPS = 1e-8
NUM_BOX_COST_DIMS = 8  # BEVFormer's BBox3DL1Cost ignores the velocity dims.


@dataclass
class DetTargets:
    """
    Ground truth of one frame, ego frame.

    Attributes:
        boxes:  [G, 10] our box layout (common/records.py).
        labels: [G] long, fine class indices.
        attrs:  [G, A] float multi-hot attributes.
        is_ego: [G] bool, True for ego rows (removed before matching).
    """

    boxes: Tensor
    labels: Tensor
    attrs: Tensor
    is_ego: Tensor


def move_targets(targets: DetTargets, device: torch.device | str) -> DetTargets:
    """Copy of `targets` on `device`."""
    return DetTargets(targets.boxes.to(device), targets.labels.to(device), targets.attrs.to(device),
                      targets.is_ego.to(device))


def filter_ego_targets(targets: DetTargets) -> DetTargets:
    """Drop ego rows: the ego is never a detection target (spec §19.3)."""
    keep = ~targets.is_ego
    return DetTargets(targets.boxes[keep], targets.labels[keep], targets.attrs[keep], targets.is_ego[keep])


def sigmoid_focal_loss(logits: Tensor, targets: Tensor, alpha: float, gamma: float) -> Tensor:
    """
    Summed sigmoid focal loss (Lin et al. 2017, eq. 5).

    Args:
        logits: [..., C]; targets: [..., C] in {0, 1}.

    Returns:
        Scalar sum over all elements.
    """
    prob = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).sum()


def focal_class_cost(cls_logits: Tensor, gt_labels: Tensor, alpha: float, gamma: float) -> Tensor:
    """
    Matching cost of predicting class gt_labels[g] with query q (BEVFormer FocalLossCost).

    Args:
        cls_logits: [Q, C]; gt_labels: [G].

    Returns:
        [Q, G] cost.
    """
    prob = cls_logits.sigmoid()
    neg = -(1 - prob + EPS).log() * (1 - alpha) * prob.pow(gamma)
    pos = -(prob + EPS).log() * alpha * (1 - prob).pow(gamma)
    return pos[:, gt_labels] - neg[:, gt_labels]


def l1_box_cost(box_code: Tensor, gt_code: Tensor, code_weights: Tensor) -> Tensor:
    """
    Weighted L1 matching cost on the first 8 code dims.

    Args:
        box_code: [Q, 10]; gt_code: [G, 10]; code_weights: [10].

    Returns:
        [Q, G] cost.
    """
    weights = code_weights[:NUM_BOX_COST_DIMS]
    diff = (box_code[:, None, :NUM_BOX_COST_DIMS] - gt_code[None, :, :NUM_BOX_COST_DIMS]).abs()
    return (diff * weights).sum(-1)


def hungarian_match(cost: Tensor) -> tuple[Tensor, Tensor]:
    """
    Optimal one-to-one assignment minimising total cost.

    Args:
        cost: [Q, G].

    Returns:
        query_idx [K], gt_idx [K] (long), K = min(Q, G).
    """
    rows, cols = linear_sum_assignment(cost.detach().float().cpu().numpy())
    return torch.as_tensor(rows, dtype=torch.long), torch.as_tensor(cols, dtype=torch.long)


def match_layer(cls_logits: Tensor, box_code: Tensor, targets: DetTargets, gt_code: Tensor,
                cfg: DetLossConfig) -> tuple[Tensor, Tensor]:
    """Hungarian match of one decoder layer's queries to the (ego-free) ground truth."""
    weights = box_code.new_tensor(cfg.code_weights)
    cost = (cfg.cls_weight * focal_class_cost(cls_logits, targets.labels, cfg.focal_alpha, cfg.focal_gamma)
            + cfg.box_l1_weight * l1_box_cost(box_code, gt_code, weights))
    return hungarian_match(cost)


def layer_loss(logits: Tensor, box_code: Tensor, targets: DetTargets, num_classes: int,
               cfg: DetLossConfig) -> dict[str, Tensor]:
    """
    Loss of one decoder layer.

    Args:
        logits:   [Q, C + A] class then attribute logits.
        box_code: [Q, 10] official regression output.
        targets:  ego-free ground truth.
        num_classes: C.
        cfg: loss weights.

    Returns:
        {"cls", "box", "attr"} scalars (already weighted).
    """
    cls_logits, attr_logits = logits[:, :num_classes], logits[:, num_classes:]
    gt_code = ours_to_official(targets.boxes)
    num_gt = max(len(targets.labels), 1)
    cls_target = torch.zeros_like(cls_logits)
    zero = logits.sum() * 0.0
    box_loss, attr_loss = zero, zero
    if len(targets.labels) > 0:
        q_idx, g_idx = match_layer(cls_logits, box_code, targets, gt_code, cfg)
        cls_target[q_idx, targets.labels[g_idx]] = 1.0
        weights = box_code.new_tensor(cfg.code_weights)
        box_loss = ((box_code[q_idx] - gt_code[g_idx]).abs() * weights).sum() / num_gt
        if attr_logits.shape[1] > 0:
            attr_loss = F.binary_cross_entropy_with_logits(attr_logits[q_idx], targets.attrs[g_idx], reduction="mean")
    cls_loss = sigmoid_focal_loss(cls_logits, cls_target, cfg.focal_alpha, cfg.focal_gamma) / num_gt
    return {"cls": cfg.cls_weight * cls_loss, "box": cfg.box_l1_weight * box_loss, "attr": cfg.attr_weight * attr_loss}


def detection_loss(all_logits: Tensor, all_box_code: Tensor, targets: DetTargets, num_classes: int,
                   cfg: DetLossConfig) -> dict[str, Tensor]:
    """
    L_det summed over decoder layers for one frame (ego removed first).

    Args:
        all_logits:   [L, Q, C + A].
        all_box_code: [L, Q, 10].
        targets: ground truth, may contain ego rows.
        num_classes: C.
        cfg: loss weights.

    Returns:
        {"det_cls", "det_box", "det_attr", "det_total"} scalars.
    """
    targets = filter_ego_targets(targets)
    sums = {"cls": 0.0, "box": 0.0, "attr": 0.0}
    for layer in range(all_logits.shape[0]):
        for key, value in layer_loss(all_logits[layer], all_box_code[layer], targets, num_classes, cfg).items():
            sums[key] = sums[key] + value
    out = {f"det_{k}": v for k, v in sums.items()}
    out["det_total"] = out["det_cls"] + out["det_box"] + out["det_attr"]
    return out


def softmax_focal_loss(logits: Tensor, labels: Tensor, gamma: float, ignore_index: int) -> Tensor:
    """
    Mean multi-class focal loss over valid cells.

    Args:
        logits: [B, M, H, W]; labels: [B, H, W] long (ignore_index skipped).
    """
    log_p = F.log_softmax(logits, dim=1)
    valid = labels != ignore_index
    safe = labels.clamp_min(0)
    log_p_t = log_p.gather(1, safe[:, None]).squeeze(1)
    loss = -((1 - log_p_t.exp()) ** gamma) * log_p_t
    return loss[valid].sum() / valid.sum().clamp_min(1)


def lovasz_grad(gt_sorted: Tensor) -> Tensor:
    """Gradient of the Lovasz extension of the Jaccard loss (Berman et al. 2018, Alg. 1)."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(probs: Tensor, labels: Tensor, ignore_index: int) -> Tensor:
    """
    Lovasz-softmax loss averaged over classes present in the labels (Berman et al. 2018).

    Args:
        probs: [B, M, H, W] softmax probabilities; labels: [B, H, W] long.
    """
    num_classes = probs.shape[1]
    flat_probs = probs.permute(0, 2, 3, 1).reshape(-1, num_classes)
    flat_labels = labels.reshape(-1)
    keep = flat_labels != ignore_index
    flat_probs, flat_labels = flat_probs[keep], flat_labels[keep]
    losses = []
    for cls in range(num_classes):
        fg = (flat_labels == cls).float()
        if fg.sum() == 0:
            continue
        errors = (fg - flat_probs[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg[perm])))
    return torch.stack(losses).mean() if losses else probs.sum() * 0.0


def map_loss(seg_logits: Tensor, labels: Tensor, cfg: DetLossConfig, ignore_index: int) -> dict[str, Tensor]:
    """
    L_map = map_focal_weight * focal + map_lovasz_weight * Lovasz (official layout).

    Args:
        seg_logits: [B, M, H, W] official map logits.
        labels:     [B, H, W] official class indices (map_layout.our_labels_to_official).
        cfg: loss weights; ignore_index: cells without map data (bev_valid).
    """
    focal = softmax_focal_loss(seg_logits, labels, cfg.focal_gamma, ignore_index)
    lovasz = lovasz_softmax(seg_logits.softmax(dim=1), labels, ignore_index)
    out = {"map_focal": cfg.map_focal_weight * focal, "map_lovasz": cfg.map_lovasz_weight * lovasz}
    out["map_total"] = out["map_focal"] + out["map_lovasz"]
    return out
