"""Smoke test: Stage 4 joint loop with a fake perception adapter (only prefixes from config train)."""
import dataclasses

import torch
from torch import nn
from torch_geometric.data import Batch

from ptw_risk.common.config import load_paths
from ptw_risk.model.config_schema import load_gnn_config, load_heads_config
from ptw_risk.model.losses import RiskLoss
from ptw_risk.model.risk_model import build_risk_model
from ptw_risk.training.config_schema import load_stage4_config
from ptw_risk.training.stage4_joint import JointModule, run_stage4
from tests.model.synthetic import make_graph


class FakePerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2)       # must stay frozen
        self.det_decoder = nn.Linear(2, 1)
        self.bev_transformer = nn.Linear(2, 2)


def test_stage4_runs_and_freezes_encoder(tmp_path):
    graphs = Batch.from_data_list([make_graph(4, 0), make_graph(3, 1)])
    perception = FakePerception()
    module = JointModule(perception, build_risk_model(load_gnn_config(), load_heads_config(), graphs),
                         RiskLoss(load_heads_config().loss))
    encoder_before = perception.encoder.weight.clone()

    def adapter(_raw):
        det_loss = perception.det_decoder(torch.ones(1, 2)).pow(2).sum()
        return graphs, det_loss

    cfg = load_stage4_config()
    cfg = dataclasses.replace(cfg, device="cpu", loop=dataclasses.replace(cfg.loop, max_epochs=1))
    paths = dataclasses.replace(load_paths(), runs_root=tmp_path)
    result = run_stage4(module, adapter, ([0, 1], [0]), cfg, paths)
    assert len(result.history) == 1
    assert torch.equal(perception.encoder.weight, encoder_before)
    assert not perception.encoder.weight.requires_grad and perception.det_decoder.weight.requires_grad
