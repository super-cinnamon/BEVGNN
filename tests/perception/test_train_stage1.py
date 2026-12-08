"""train_stage1.py helpers on toy tensors (no official model needed)."""
import numpy as np
import torch

from ptw_risk.perception.box_codec import ours_to_official
from ptw_risk.perception.config_schema import load_stage1_config
from ptw_risk.perception.dataset import Stage1Sample
from ptw_risk.perception.losses import DetTargets
from ptw_risk.perception.train_stage1 import EarlyStopper, LossContext, optimisation_step, stage1_loss
from ptw_risk.perception.train_stage1b import is_general_step


def test_stage1_loss_with_and_without_map():
    ctx = LossContext(num_classes=8, map_channel_index=[1, 2, 3, 4, 5, 0], weights=load_stage1_config().loss)
    targets = DetTargets(torch.tensor([[5.0, 1, 0.7, 0.8, 2.0, 1.4, 0, 1, 0, 0]]), torch.tensor([4]),
                         torch.zeros(1, 8), torch.tensor([False]))
    head = {"all_cls_scores": torch.zeros(2, 1, 3, 16, requires_grad=True),
            "all_bbox_preds": ours_to_official(torch.zeros(2, 1, 3, 10) + 1.0),
            "seg_preds": torch.zeros(1, 6, 200, 400, requires_grad=True)}
    no_map = stage1_loss(head, Stage1Sample("t", "carla", [], targets, None), ctx)
    assert "map_total" not in no_map and no_map["total"] > 0
    with_map = stage1_loss(head, Stage1Sample("t", "carla", [], targets, np.zeros((400, 200), int)), ctx)
    assert with_map["total"] > no_map["total"]
    with_map["total"].backward()
    assert head["seg_preds"].grad is not None


def test_optimisation_step_reduces_loss():
    w = torch.nn.Parameter(torch.tensor([3.0]))
    opt = torch.optim.SGD([w], lr=0.1)
    first = optimisation_step((w ** 2).sum(), opt, [w], 10.0)
    second = optimisation_step((w ** 2).sum(), opt, [w], 10.0)
    assert second < first


def test_early_stopper():
    stopper = EarlyStopper(patience=2)
    assert [stopper.update(v) for v in (0.1, 0.2, 0.2, 0.15)] == [False, False, False, True]


def test_general_step_ratio():
    rng = np.random.default_rng(0)
    frac = np.mean([is_general_step(rng, 0.1) for _ in range(5000)])
    assert abs(frac - 0.1) < 0.02
