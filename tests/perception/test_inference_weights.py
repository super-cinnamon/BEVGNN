"""Tests for perception/inference.py: loading (or skipping) the Stage 1 checkpoint."""
import logging

import pytest
import torch

from ptw_risk.perception.inference import load_stage1_weights
from ptw_risk.training.checkpoints import save_checkpoint


def test_missing_checkpoint_is_an_error_by_default(tmp_path):
    with pytest.raises(FileNotFoundError, match="allow_missing_stage1"):
        load_stage1_weights(torch.nn.Linear(2, 2), tmp_path / "none.pt", allow_missing=False)


def test_missing_checkpoint_allowed_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        load_stage1_weights(torch.nn.Linear(2, 2), tmp_path / "none.pt", allow_missing=True)
    assert "zero-shot" in caplog.text


def test_existing_checkpoint_is_loaded(tmp_path):
    source, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    save_checkpoint(tmp_path / "w.pt", source, None, 0, {})
    load_stage1_weights(target, tmp_path / "w.pt", allow_missing=False)
    assert torch.equal(source.weight, target.weight)


def test_publish_checkpoint_copies_to_kept_location(tmp_path):
    from ptw_risk.perception.run_stage1 import publish_checkpoint

    source = tmp_path / "run" / "stage1_last.pt"
    source.parent.mkdir()
    source.write_bytes(b"weights")
    kept = publish_checkpoint(source, tmp_path / "weights" / "perception" / "equirect" / "budget" / "stage1_last.pt")
    assert kept.read_bytes() == b"weights"
