"""
evaluate.py

CLI for the benchmark report (spec §17, Stage 5): scores the test graphs with each trained
Stage 3 run listed in configs/eval/benchmark.yaml and writes report.md + CSVs.

Usage:
    python scripts/evaluate.py --benchmark eval/benchmark.yaml
"""
from __future__ import annotations

import argparse

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.evaluation.benchmark_report import run_benchmark
from ptw_risk.evaluation.config_schema import load_benchmark_config, load_metrics_config


def parse_args() -> argparse.Namespace:
    """Command-line arguments (config paths are relative to configs/ unless absolute)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", default="eval/benchmark.yaml")
    parser.add_argument("--metrics", default="eval/metrics.yaml")
    parser.add_argument("--paths", default="paths.yaml")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Load configs and write the benchmark report."""
    args = parse_args()
    setup_logging(args.log_level)
    run_benchmark(load_benchmark_config(args.benchmark), load_metrics_config(args.metrics), load_paths(args.paths))


if __name__ == "__main__":
    main()
