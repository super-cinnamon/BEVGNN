"""extract_queries.py on a toy decoder + head with the official output conventions."""
import numpy as np
import torch
from torch import nn

from ptw_risk.perception.box_codec import ours_to_official
from ptw_risk.perception.config_schema import load_qwen_drive_config
from ptw_risk.perception.extract_queries import extract_frame_queries, install_query_tap

L, Q, D, C, A = 2, 5, 4, 8, 8
MAP = ["driveable", "road_line", "road_edge", "crosswalk", "walkway", "background"]


class ToyDecoder(nn.Module):
    def forward(self, x):
        return x.permute(1, 0, 2).unsqueeze(0).repeat(L, 1, 1, 1) * torch.arange(1, L + 1).view(L, 1, 1, 1), None


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.decoder = ToyDecoder()
        self.cls = nn.Linear(D, C + A)

    def forward(self, x):
        states, _ = self.transformer.decoder(x)  # [L, Q, B, D]
        hs = states.permute(0, 2, 1, 3)
        boxes = ours_to_official(torch.tensor([[1.0, 2.0, 0.5, 0.8, 2.0, 1.5, 0.0, 1.0, 3.0, 0.0]]).repeat(Q, 1))
        seg = torch.zeros(1, 6, 200, 400)
        seg[:, 1] = 10.0  # official driveable_surface
        return {"all_cls_scores": self.cls(hs), "all_bbox_preds": boxes.expand(L, 1, Q, 10), "seg_preds": seg}


def test_extract_frame_queries():
    cfg = load_qwen_drive_config()
    model = nn.Module()
    model.bev_modeling = nn.Module()
    model.bev_modeling.head = ToyHead()
    tap = install_query_tap(model, cfg)
    x = torch.randn(1, Q, D)
    fq = extract_frame_queries(lambda: model.bev_modeling.head(x), tap, "tok", C, MAP, cfg)
    tap.remove()
    assert fq.queries.shape == (Q, D) and np.allclose(fq.queries, 2 * x[0].numpy(), atol=1e-6)
    assert fq.boxes.shape == (Q, 10) and np.allclose(fq.boxes[0, :6], [1.0, 2.0, 0.5, 0.8, 2.0, 1.5], atol=1e-5)
    assert fq.class_logits.shape == (Q, C) and fq.conf.shape == (Q,)
    assert fq.map_probs.shape == (6, 400, 200) and fq.map_probs[0].min() > 0.99
    assert fq.sample_token == "tok"
