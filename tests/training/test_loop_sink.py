"""The training loop sends step losses and epoch metrics to an optional metric sink."""
import torch
from torch import nn

from ptw_risk.training.config_schema import LoopConfig
from ptw_risk.training.loop import LoopParts, fit


class ListSink:
    def __init__(self):
        self.rows = []

    def log(self, metrics, step):
        self.rows.append((step, dict(metrics)))


def test_fit_logs_to_sink(tmp_path):
    model = nn.Linear(2, 1)
    batches = [torch.randn(4, 2) for _ in range(3)]
    sink = ListSink()
    parts = LoopParts(torch.optim.SGD(model.parameters(), lr=0.1), batches, batches,
                      lambda m, b: {"total": m(b).pow(2).mean()}, lambda m, loader: {"score": 1.0}, sink)
    cfg = LoopConfig(max_epochs=2, patience=5, monitor="score", mode="max", grad_clip_norm=1.0, log_every_steps=1)
    fit(model, parts, cfg, tmp_path)
    steps = [step for step, row in sink.rows if "train/step_loss" in row]
    epochs = [(step, row) for step, row in sink.rows if "val/score" in row]
    assert steps == [0, 1, 2, 3, 4, 5]
    assert [s for s, _ in epochs] == [3, 6] and epochs[1][1]["epoch"] == 1
    assert steps == sorted(steps)


def test_fit_logs_loss_parts_and_extras(tmp_path):
    model = nn.Linear(2, 1)
    batches = [torch.randn(4, 2) for _ in range(2)]
    sink = ListSink()

    def step(m, b):
        a = m(b).pow(2).mean()
        return {"part_a": a, "total": 2 * a}

    parts = LoopParts(torch.optim.SGD(model.parameters(), lr=0.1), batches, batches, step,
                      lambda m, loader: {"score": 1.0}, sink, lambda m, epoch: {"extra": float(epoch)})
    cfg = LoopConfig(max_epochs=2, patience=5, monitor="score", mode="max", grad_clip_norm=1.0, log_every_steps=1)
    fit(model, parts, cfg, tmp_path)
    assert all("train/step_part_a" in row for _, row in sink.rows if "train/step_loss" in row)
    extras = [(step, row) for step, row in sink.rows if "extra" in row]
    assert [(s, r["extra"]) for s, r in extras] == [(2, 0.0), (4, 1.0)]
    assert all("train/epoch_part_a" in r for _, r in extras)
