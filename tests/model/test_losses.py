

def test_ego_pair_weights_and_weighted_pair_loss():
    import torch
    from types import SimpleNamespace

    from ptw_risk.model.config_schema import LossConfig
    from ptw_risk.model.losses import ego_pair_weights, pair_loss

    cfg = LossConfig("focal", 0.75, 2.0, 100.0, False, 0.0, {"action": 1.0, "pair": 1.0, "scene": 1.0},
                     ego_pair_weight=10.0, near_pair_weight=3.0, near_radius_m=20.0)
    batch = SimpleNamespace(edge_index=torch.tensor([[1, 1, 2], [0, 2, 3]]),
                            is_ego=torch.tensor([True, False, False, False]),
                            pos=torch.tensor([[0.0, 0.0], [5.0, 0.0], [15.0, 0.0], [40.0, 0.0]]))
    w = ego_pair_weights(batch, cfg)
    assert w.tolist() == [10.0, 3.0, 1.0]
    logits, y = torch.tensor([2.0, -1.0, 0.5]), torch.tensor([1.0, 0.0, -1.0])
    assert torch.isfinite(pair_loss(logits, y, cfg, w))
    off = LossConfig("focal", 0.75, 2.0, 100.0, False, 0.0, {"action": 1.0, "pair": 1.0, "scene": 1.0})
    assert ego_pair_weights(batch, off) is None


def test_physics_prior_closer_is_riskier_and_correction_is_bounded():
    import torch

    from ptw_risk.model.physics_prior import PhysicsPrior, combine_with_prior

    prior = PhysicsPrior(5.0)
    pos = torch.tensor([[0.0, 0.0], [5.0, 0.0], [30.0, 0.0]])
    vel = torch.tensor([[2.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    logits = prior(pos, vel, torch.tensor([[1, 2], [0, 0]]))
    assert logits[0] > logits[1]
    out = combine_with_prior(logits, torch.tensor([100.0, -100.0]), 2.0)
    assert torch.allclose(out - logits, torch.tensor([2.0, -2.0]))


def test_ego_ring_scope_masks_far_pairs():
    import torch
    from types import SimpleNamespace
    from ptw_risk.model.losses import ego_ring_mask, pair_loss
    # nodes: 0 ego, 1 at 5 m, 2 at 15 m, 3 at 40 m, 4 at 45 m
    pos = torch.tensor([[0.0, 0.0], [5.0, 0.0], [0.0, 15.0], [40.0, 0.0], [0.0, 45.0]])
    edge_index = torch.tensor([[0, 3, 1, 1, 3], [3, 0, 2, 3, 4]])
    batch = SimpleNamespace(pos=pos, is_ego=torch.tensor([1, 0, 0, 0, 0]), edge_index=edge_index)
    mask = ego_ring_mask(batch, 20.0)
    assert mask.tolist() == [True, True, True, False, False]
    cfg = SimpleNamespace(pair_loss="focal", focal_alpha=0.75, focal_gamma=2.0)
    logits, y = torch.tensor([0.0, 0.0, 0.0, 9.0, -9.0]), torch.tensor([0, 0, 0, 0, 1])
    scoped = pair_loss(logits, y, cfg, None, mask)
    assert torch.isclose(scoped, pair_loss(logits[:3], y[:3], cfg))


def test_ego_ring_slice_matches_loss_scope():
    import numpy as np
    import pandas as pd

    from ptw_risk.evaluation.ego_risk import slice_masks
    pairs = pd.DataFrame({"sender_ego": [True, False, False], "receiver_ego": [False, False, False],
                          "sender_dist_m": [0.0, 5.0, 5.0], "receiver_dist_m": [40.0, 15.0, 40.0]})
    assert np.array_equal(slice_masks(pairs, [20.0])["ego_ring_20m"], [True, True, False])
