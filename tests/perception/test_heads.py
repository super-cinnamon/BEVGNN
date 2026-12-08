"""class_head.py and heads_config.py on toy modules with the official attribute layout."""
import math

import torch
from torch import nn

from ptw_risk.common.dataset_config import load_categories
from ptw_risk.perception.class_head import prior_bias, replace_class_layers, split_logits
from ptw_risk.perception.config_schema import load_qwen_drive_config
from ptw_risk.perception.heads_config import OccupancyStub, disable_occupancy, occupancy_disabled
from tests.perception.helpers import ToyModel


def test_replace_class_layers_copies_rows_and_keeps_regression():
    cfg = load_qwen_drive_config()
    names = load_categories().names()
    model = ToyModel()
    model.bev_modeling.head.bbox_coder = type("Coder", (), {"num_classes": 7})()
    old = model.bev_modeling.head.cls_branches[0][-1]
    reg_before = model.bev_modeling.head.reg_branches[0][-1].weight.clone()
    out = replace_class_layers(model, names, cfg)
    assert out == len(names) + len(cfg.attribute_names)
    new = model.bev_modeling.head.cls_branches[1][-1]
    assert new.out_features == out
    moto, bicycle = names.index("motorcycle"), cfg.official_det_classes.index("bicycle")
    assert torch.equal(model.bev_modeling.head.cls_branches[0][-1].weight[moto], old.weight[bicycle])
    # Attribute rows start at zero weight and the prior bias.
    assert torch.all(new.weight[len(names):] == 0)
    assert math.isclose(float(new.bias[-1].detach()), prior_bias(cfg.new_logit_prior), rel_tol=1e-6)
    assert torch.equal(model.bev_modeling.head.reg_branches[0][-1].weight, reg_before)
    assert model.bev_modeling.head.num_classes == out and model.bev_modeling.head.bbox_coder.num_classes == out
    cls, attrs = split_logits(torch.zeros(3, out), len(names))
    assert cls.shape == (3, len(names)) and attrs.shape == (3, len(cfg.attribute_names))


def test_prior_bias():
    assert math.isclose(torch.sigmoid(torch.tensor(prior_bias(0.01))).item(), 0.01, rel_tol=1e-5)


def test_disable_occupancy_keeps_official_call_pattern_working():
    cfg = load_qwen_drive_config()
    model = nn.Module()
    model.bev_modeling = nn.Module()
    model.bev_modeling.head = nn.Module()
    t = nn.Module()
    t.occ_decoder = nn.Conv3d(4, 4, 3)
    t.occ_pred_head = nn.Linear(4, 10)
    model.bev_modeling.head.transformer = t
    assert disable_occupancy(model, cfg) == cfg.occupancy_modules
    assert occupancy_disabled(model, cfg)
    # Official: occ_feat = occ_decoder(bev_feat).permute(0, 4, 3, 2, 1); occ_pred = occ_pred_head(occ_feat)
    occ_feat = t.occ_decoder(torch.zeros(2, 4, 16, 20, 20)).permute(0, 4, 3, 2, 1)
    occ_pred = t.occ_pred_head(occ_feat)
    assert occ_pred.shape[0] == 2 and occ_pred.numel() == 0
    assert isinstance(t.occ_decoder, OccupancyStub)
