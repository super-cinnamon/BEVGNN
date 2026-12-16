"""Stage 1 loop resumes from stage1_last.pt (train_stage1(resume=True)), heavy parts stubbed."""
from types import SimpleNamespace

import torch
from torch import nn

import ptw_risk.perception.extract_queries as extract_queries
import ptw_risk.perception.train_stage1 as ts


class FakeDataset:
    def __init__(self):
        self.epochs = []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)

    def __len__(self):
        return 4


def run(tmp_path, monkeypatch, epochs, resume):
    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    monkeypatch.setattr(extract_queries, "install_query_tap", lambda *a, **k: SimpleNamespace(remove=lambda: None))
    monkeypatch.setattr(ts, "build_optimizer", lambda m, cfg: torch.optim.SGD(m.parameters(), lr=0.1))
    monkeypatch.setattr(ts, "trainable_parameters", lambda m: list(m.parameters()))
    monkeypatch.setattr(ts, "run_epoch", lambda *a, **k: 1.0)
    dataset = FakeDataset()
    cfg = SimpleNamespace(epochs=epochs, early_stop_patience=3, grad_clip_norm=1.0)
    path = ts.train_stage1(SimpleNamespace(model=model), dataset, None, cfg, None, tmp_path, resume=resume)
    return dataset.epochs, path


def test_resume_continues_with_next_epoch(tmp_path, monkeypatch):
    first, path = run(tmp_path, monkeypatch, epochs=2, resume=True)   # nothing to resume yet
    assert first == [0, 1] and torch.load(path, weights_only=False)["epoch"] == 1
    second, _ = run(tmp_path, monkeypatch, epochs=3, resume=True)
    assert second == [2]
    fresh, _ = run(tmp_path, monkeypatch, epochs=3, resume=False)
    assert fresh == [0, 1, 2]
