"""losses.py: focal values, Hungarian matching, ego never a target, Lovasz."""
import math

import torch

from ptw_risk.perception.box_codec import ours_to_official
from ptw_risk.perception.config_schema import load_stage1_config
from ptw_risk.perception.losses import (DetTargets, detection_loss, filter_ego_targets, hungarian_match,
                                        lovasz_softmax, map_loss, sigmoid_focal_loss)

CFG = load_stage1_config().loss


def box(x, y):
    return [x, y, 0.8, 1.8, 4.5, 1.5, 0.0, 1.0, 0.0, 0.0]


def test_focal_hand_value():
    # p = 0.5, target 1: alpha * (1 - p)^2 * ln 2 = 0.25 * 0.25 * ln 2
    value = sigmoid_focal_loss(torch.zeros(1, 1), torch.ones(1, 1), 0.25, 2.0)
    assert math.isclose(value.item(), 0.0625 * math.log(2), rel_tol=1e-6)


def test_hungarian_3x3():
    cost = torch.tensor([[1.0, 2.0, 8.0], [8.0, 5.0, 2.0], [3.0, 9.0, 9.0]])
    q, g = hungarian_match(cost)
    assert cost[q, g].sum().item() == 7.0  # greedy would give 1 + 2 + 9 = 12


def test_filter_ego():
    t = DetTargets(torch.zeros(2, 10), torch.tensor([0, 4]), torch.zeros(2, 3), torch.tensor([True, False]))
    kept = filter_ego_targets(t)
    assert kept.labels.tolist() == [4]


def test_ego_only_frame_gives_no_object_targets():
    # A query sits exactly on the ego. The only ground-truth row is the ego: after filtering,
    # nothing is matched, the box loss is zero and the class target is "no object".
    targets = DetTargets(torch.tensor([box(0.0, 0.0)]), torch.tensor([4]), torch.zeros(1, 8), torch.tensor([True]))
    logits = torch.full((1, 2, 16), -2.0)
    logits[0, 0, 4] = 3.0
    code = ours_to_official(torch.tensor([[box(0.0, 0.0), box(10.0, 10.0)]]))
    losses = detection_loss(logits, code, targets, 8, CFG)
    assert losses["det_box"].item() == 0.0
    expected = CFG.cls_weight * sigmoid_focal_loss(logits[0, :, :8], torch.zeros(2, 8), CFG.focal_alpha, CFG.focal_gamma)
    assert math.isclose(losses["det_cls"].item(), expected.item(), rel_tol=1e-6)


def test_good_prediction_beats_bad_one():
    targets = DetTargets(torch.tensor([box(5.0, 1.0)]), torch.tensor([0]), torch.zeros(1, 8), torch.tensor([False]))
    good_logits = torch.full((2, 3, 16), -4.0)
    good_logits[:, 1, 0] = 4.0
    good = ours_to_official(torch.tensor([[box(30, 30), box(5.0, 1.0), box(-20, 3)]] * 2))
    bad = ours_to_official(torch.tensor([[box(30, 30), box(9.0, -3.0), box(-20, 3)]] * 2))
    loss_good = detection_loss(good_logits, good, targets, 8, CFG)["det_total"]
    loss_bad = detection_loss(torch.zeros(2, 3, 16), bad, targets, 8, CFG)["det_total"]
    assert loss_good < loss_bad and loss_good.item() < 0.1


def test_lovasz_zero_for_perfect_and_map_loss_ignores_cells():
    labels = torch.tensor([[[0, 1], [1, -1]]])
    probs = torch.zeros(1, 2, 2, 2)
    probs[0, 0, 0, 0] = 1.0
    probs[0, 1, 0, 1] = probs[0, 1, 1, 0] = 1.0
    probs[0, 0, 1, 1] = 1.0
    assert lovasz_softmax(probs, labels, -1).item() == 0.0
    out = map_loss(torch.log(probs.clamp_min(1e-6)), labels, CFG, -1)
    assert out["map_total"].item() < 1e-3
