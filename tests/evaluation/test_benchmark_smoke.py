"""Smoke test: train a tiny Stage 3 run, then produce the benchmark report from it."""
import dataclasses

from ptw_risk.common.config import load_paths
from ptw_risk.common.io.json_io import write_json
from ptw_risk.evaluation.benchmark_report import run_benchmark
from ptw_risk.evaluation.config_schema import BenchmarkEntry, load_benchmark_config, load_metrics_config
from ptw_risk.model.config_schema import load_gnn_config, load_heads_config
from ptw_risk.training.config_schema import load_stage3_config
from ptw_risk.training.stage3_train import run_stage3
from tests.training.test_stage3_smoke import write_fake_cache


def test_benchmark_report(tmp_path):
    paths = dataclasses.replace(load_paths(), data_root=tmp_path / "data", graph_root=tmp_path / "graphs",
                                runs_root=tmp_path / "runs")
    cfg = load_stage3_config()
    cfg = dataclasses.replace(cfg, device="cpu", batch_size=4, run_name="run_eq",
                              loop=dataclasses.replace(cfg.loop, max_epochs=1))
    write_fake_cache(paths, cfg)
    write_json({"train": ["a", "b"], "val": ["c"], "test": ["c", "d"]}, paths.data_root / cfg.splits_file)
    write_json({"c": "cut_in", "d": "door_opening"}, paths.data_root / "scenario_types.json")
    run_stage3(cfg, paths, load_gnn_config(), load_heads_config())
    bench = dataclasses.replace(load_benchmark_config(), device="cpu", edge_rule=cfg.edge_rule,
                                entries=[BenchmarkEntry(cfg.format, "matched_budget", cfg.model_ver, "run_eq")])
    report = run_benchmark(bench, load_metrics_config(), paths)
    text = report.read_text()
    assert "cut_in" in text and "door_opening" in text and (report.parent / "pairs.csv").exists()
