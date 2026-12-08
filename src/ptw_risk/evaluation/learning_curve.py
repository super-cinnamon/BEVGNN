"""
learning_curve.py

Metric vs training-set fraction (spec §17, §20: decide on more data from learning curves).
Each Stage 3 run with data_fraction f writes history.json; we take its best validation
value of the monitored metric.

Inputs : {fraction: run directory}, metric name, mode
Outputs: DataFrame (fraction, best value, best epoch), sorted by fraction
Used by: evaluation/benchmark_report.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from ptw_risk.common.io.json_io import read_json


def best_from_history(history: list[dict], metric: str, mode: str) -> tuple[float, int]:
    """(best value, epoch) of `metric` in a history list; NaN values are skipped."""
    values = [(h[metric], h["epoch"]) for h in history if not math.isnan(h[metric])]
    if not values:
        return float("nan"), -1
    return max(values) if mode == "max" else min(values)


def learning_curve_table(runs: dict[float, Path], metric: str, mode: str) -> pd.DataFrame:
    """
    One row per training fraction.

    Args:
        runs:   fraction -> run directory containing history.json.
        metric: e.g. "val_pair_ap".
        mode:   "max" or "min".
    """
    rows = []
    for fraction, run_dir in sorted(runs.items()):
        value, epoch = best_from_history(read_json(Path(run_dir) / "history.json"), metric, mode)
        rows.append({"fraction": fraction, metric: value, "best_epoch": epoch})
    return pd.DataFrame(rows)
