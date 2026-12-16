"""
physics_prior.py

Physics prior for pair risk: a logistic score of constant-velocity closest approach, which
generalises across scenario types because it is kinematics, not learned scene cues.

    prior_logit = b + w_d * d*/10 + w_r * |p|/10 + w_t * t*/H

d* and t* are the distance and time of closest approach within the horizon H (pairs moving
at constant velocity, graphs/edge_features.closest_approach), |p| the distance now. Only
these 4 numbers are learned, so the prior cannot memorise scenes. The risk model adds a
bounded learned correction on top (risk_model.py):

    pair_logit = prior_logit + c * tanh(head_logit / c),  c = prior_max_correction,

so on unseen scenario types the score stays within c logits of the physics.

Inputs : pos [N, 2], vel [N, 2] (ego frame, m, m/s), edge_index [2, E]
Outputs: prior logits [E]
Used by: model/risk_model.py
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ptw_risk.graphs.edge_features import closest_approach


class PhysicsPrior(nn.Module):
    """Learned logistic prior on (d*, distance now, t*)."""

    def __init__(self, horizon_s: float) -> None:
        super().__init__()
        self.horizon_s = horizon_s
        # Start from "closer at closest approach and now = riskier"; trained with the rest.
        self.weight = nn.Parameter(torch.tensor([-3.0, -1.0, 0.0]))
        self.bias = nn.Parameter(torch.tensor(-1.0))

    def features(self, pos: Tensor, vel: Tensor, edge_index: Tensor) -> Tensor:
        """[E, 3] normalised (d*, distance now, t*) of each edge."""
        sender, receiver = edge_index
        rel_pos, rel_vel = (pos[sender] - pos[receiver]).float(), (vel[sender] - vel[receiver]).float()
        t_star, d_star = closest_approach(rel_pos, rel_vel, self.horizon_s)
        return torch.stack([d_star / 10.0, rel_pos.norm(dim=-1) / 10.0, t_star / self.horizon_s], dim=-1)

    def forward(self, pos: Tensor, vel: Tensor, edge_index: Tensor) -> Tensor:
        """[E] prior logits."""
        return self.features(pos, vel, edge_index) @ self.weight + self.bias


def combine_with_prior(prior_logit: Tensor, head_logit: Tensor, max_correction: float) -> Tensor:
    """prior + bounded correction c * tanh(head / c)."""
    return prior_logit + max_correction * torch.tanh(head_logit / max_correction)
