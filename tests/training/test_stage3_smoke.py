"""Smoke test: Stage 3 end to end on tiny synthetic graph caches (CPU, a few steps)."""
import dataclasses

import pytest
import torch

from ptw_risk.common.config import load_paths
from ptw_risk.common.io.json_io import read_json, write_json
from ptw_risk.model.config_schema import load_gnn_config, load_heads_config
from ptw_risk.training.config_schema import load_stage3_config
from ptw_risk.training.graph_dataset import graph_cache_dir
from ptw_risk.training.stage3_train import run_stage3
from tests.model.synthetic import make_graph


def write_fake_cache(paths, cfg):
    cache = graph_cache_dir(paths.graph_root, cfg.format, cfg.model_ver, cfg.edge_rule)
    cache.mkdir(parents=True)
    for index, scene in enumerate(["a", "b", "c", "d"]):
        graphs = [make_graph(4, seed=10 * index + k, risky=(k % 2 == 0)) for k in range(3)]
        torch.save(graphs, cache / f"{scene}.pt")
    write_json({"train": ["a", "b", "c"], "val": ["d"]}, paths.data_root / cfg.splits_file)


@pytest.mark.parametrize("baseline", ["none", "no_edge", "categorical_edge"])
def test_stage3_runs(tmp_path, baseline):
    paths = dataclasses.replace(load_paths(), data_root=tmp_path / "data", graph_root=tmp_path / "graphs",
                                runs_root=tmp_path / "runs")
    cfg = load_stage3_config()
    loop = dataclasses.replace(cfg.loop, max_epochs=2, log_every_steps=1)
    ablation = dataclasses.replace(cfg.ablation, baseline=baseline, with_query_vectors=False, query_slice=(0, 4))
    cfg = dataclasses.replace(cfg, device="cpu", batch_size=4, loop=loop, ablation=ablation)
    write_fake_cache(paths, cfg)
    result = run_stage3(cfg, paths, load_gnn_config(), load_heads_config())
    assert len(result.history) == 2 and 0.0 <= result.best_value <= 1.0
    assert (paths.runs_root / cfg.run_name / "best.pt").exists()
    assert len(read_json(paths.runs_root / cfg.run_name / "history.json")) == 2
