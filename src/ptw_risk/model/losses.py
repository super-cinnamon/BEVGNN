"""
losses.py

Training losses of the risk model (spec §15):
- actions: cross-entropy (ignore label -1);
- pairs:   sigmoid focal loss (Lin et al., ICCV 2017, eq. 5) or positively weighted BCE,
           because only ~0.6-0.9 % of pairs are positive (ignore label -1);
- scene:   BCE on the scene logit;
- total:   learned uncertainty weighting sum_k exp(-s_k) L_k + s_k (Kendall, Gal, Cipolla,
           CVPR 2018, eq. 7 in the simplified form used by the spec), or fixed weights.

Inputs : model outputs dict, labels from the PyG batch
Outputs: dict of scalar losses ("action", "pair", "scene", "total")
Used by: training/stage3_train.py, training/stage4_joint.py
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ptw_risk.model.config_schema import LossConfig

IGNORE = -1
TASKS = ("action", "pair", "scene")


def action_loss(node_logits: Tensor, y_action: Tensor) -> Tensor:
    """Cross-entropy over nodes with a valid label; 0 when there is none. [N, C], [N] -> scalar."""
    valid = y_action != IGNORE
    if not valid.any():
        return node_logits.sum() * 0.0
    return F.cross_entropy(node_logits[valid], y_action[valid])


def weighted_mean(values: Tensor, weights: Tensor | None) -> Tensor:
    """Mean of `values`, weighted when `weights` is given."""
    if weights is None:
        return values.mean()
    return (values * weights).sum() / weights.sum().clamp(min=1e-12)


def focal_loss(logits: Tensor, targets: Tensor, alpha: float, gamma: float, weights: Tensor | None = None) -> Tensor:
    """
    Mean (or `weights`-weighted mean) sigmoid focal loss.

    FL = -alpha_t (1 - p_t)^gamma log(p_t), alpha_t = alpha for positives, 1 - alpha otherwise.

    Args:
        logits:  [E] raw logits.
        targets: [E] in {0, 1}.
        alpha, gamma: focal parameters (config).
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return weighted_mean(alpha_t * (1 - p_t) ** gamma * bce, weights)


def ego_pair_weights(batch, cfg: LossConfig) -> Tensor | None:
    """
    [E] per-edge weights of the ego-centred weighting (None when it is off): ego_pair_weight
    for edges touching the ego, near_pair_weight for edges with both nodes within
    near_radius_m of the ego (graph positions, ego frame), the larger when both hold, else 1.
    """
    if cfg.ego_pair_weight == 1.0 and cfg.near_pair_weight == 1.0:
        return None
    sender, receiver = batch.edge_index
    is_ego = batch.is_ego.bool()
    near = torch.linalg.norm(batch.pos.float(), dim=-1) <= cfg.near_radius_m
    weights = torch.ones(sender.shape[0], device=batch.pos.device)
    weights = torch.where(near[sender] & near[receiver], torch.full_like(weights, cfg.near_pair_weight), weights)
    ego_edge = is_ego[sender] | is_ego[receiver]
    return torch.where(ego_edge, torch.maximum(weights, torch.full_like(weights, cfg.ego_pair_weight)), weights)


def ego_ring_mask(batch, radius_m: float) -> Tensor:
    """
    [E] True for edges in the ego ring: touching the ego, or with both nodes within radius_m
    of the ego (graph positions, ego frame). Same slice as evaluation/ego_risk.py ego_ring_<R>m.
    """
    sender, receiver = batch.edge_index
    is_ego = batch.is_ego.bool()
    near = torch.linalg.norm(batch.pos[:, :2].float(), dim=-1) <= radius_m
    return is_ego[sender] | is_ego[receiver] | (near[sender] & near[receiver])


def pair_loss(pair_logits: Tensor, y_pair: Tensor, cfg: LossConfig, weights: Tensor | None = None,
              scope: Tensor | None = None) -> Tensor:
    """
    Pair loss over edges with a valid label (focal or weighted BCE, from config), optionally per-edge
    weighted and restricted to the edges where `scope` [E] is True.
    """
    valid = y_pair != IGNORE
    if scope is not None:
        valid = valid & scope
    if not valid.any():
        return pair_logits.sum() * 0.0
    logits, targets = pair_logits[valid], y_pair[valid].float()
    w = None if weights is None else weights[valid]
    if cfg.pair_loss == "focal":
        return focal_loss(logits, targets, cfg.focal_alpha, cfg.focal_gamma, w)
    pos_weight = torch.tensor(cfg.pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    return weighted_mean(bce, w)


def scene_loss(scene_logit: Tensor, y_scene: Tensor) -> Tensor:
    """BCE on scene logits [B] against labels [B] (ignore -1)."""
    y_scene = y_scene.view(-1).float()
    valid = y_scene != IGNORE
    if not valid.any():
        return scene_logit.sum() * 0.0
    return F.binary_cross_entropy_with_logits(scene_logit[valid], y_scene[valid])


class UncertaintyWeighting(nn.Module):
    """Learned log-variances s_k; total = sum_k exp(-s_k) L_k + s_k."""

    def __init__(self, tasks: tuple[str, ...], init_log_var: float) -> None:
        super().__init__()
        self.tasks = tasks
        self.log_vars = nn.Parameter(torch.full((len(tasks),), init_log_var))

    def forward(self, losses: dict[str, Tensor]) -> Tensor:
        """Weighted total of the per-task losses (scalar)."""
        terms = [torch.exp(-self.log_vars[k]) * losses[t] + self.log_vars[k] for k, t in enumerate(self.tasks)]
        return torch.stack(terms).sum()


class RiskLoss(nn.Module):
    """All risk-model losses and their combination."""

    def __init__(self, cfg: LossConfig, ego_ring_radius_m: float | None = None) -> None:
        """ego_ring_radius_m: when set, the pair loss covers only ego-ring edges (ego_ring_mask)."""
        super().__init__()
        self.cfg = cfg
        self.ego_ring_radius_m = ego_ring_radius_m
        self.weighting = UncertaintyWeighting(TASKS, cfg.init_log_var) if cfg.uncertainty_weighting else None

    def forward(self, outputs: dict[str, Tensor], batch) -> dict[str, Tensor]:
        """
        Args:
            outputs: RiskModel output dict.
            batch:   PyG batch with y_action [N], y_pair [E], y_scene [B].

        Returns:
            {"action", "pair", "scene", "total"} scalar tensors.
        """
        losses = {
            "action": action_loss(outputs["node_logits"], batch.y_action),
            "pair": pair_loss(outputs["pair_logits"], batch.y_pair, self.cfg, ego_pair_weights(batch, self.cfg),
                              None if self.ego_ring_radius_m is None else ego_ring_mask(batch, self.ego_ring_radius_m)),
            "scene": scene_loss(outputs["scene_logit"], batch.y_scene),
        }
        losses["total"] = self.combine(losses)
        return losses

    def combine(self, losses: dict[str, Tensor]) -> Tensor:
        """Uncertainty weighting if enabled, else the fixed config weights."""
        if self.weighting is not None:
            return self.weighting(losses)
        return sum(self.cfg.fixed_weights[t] * losses[t] for t in TASKS)
