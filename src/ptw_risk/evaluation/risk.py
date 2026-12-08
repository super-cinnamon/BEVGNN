"""
risk.py

Risk metrics for pairs and scenes (spec §17): precision-recall curve, PR-AUC as average
precision AP = sum_n (R_n - R_{n-1}) P_n over distinct score thresholds (the step-wise
definition, as in scikit-learn's average_precision_score), recall at a fixed precision,
and the same per scenario type. Implemented with NumPy only.

Inputs : scores [M] (any real, higher = riskier), binary labels [M]
Outputs: floats / DataFrames
Used by: training/stage3_train.py, evaluation/benchmark_report.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pr_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Precision and recall at every distinct score threshold (highest threshold first).

    Args:
        scores: [M] floats.
        labels: [M] {0, 1}.

    Returns:
        precision [K], recall [K] with K = number of distinct scores (NaN recall if no positive).
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order].astype(float)
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1.0 - sorted_labels)
    last_of_tie = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tp, fp = tp[last_of_tie], fp[last_of_tie]
    n_pos = sorted_labels.sum()
    recall = tp / n_pos if n_pos > 0 else np.full_like(tp, np.nan)
    return tp / (tp + fp), recall


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    PR-AUC as step-wise average precision; NaN when there is no positive label.

    Example:
        scores [0.9, 0.8, 0.7, 0.6], labels [1, 0, 1, 0] -> 0.5 * 1 + 0.5 * 2/3 = 0.8333.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    if len(scores) == 0 or labels.sum() == 0:
        return float("nan")
    precision, recall = pr_curve(scores, labels)
    recall_steps = np.diff(np.r_[0.0, recall])
    return float((recall_steps * precision).sum())


def recall_at_precision(scores: np.ndarray, labels: np.ndarray, min_precision: float) -> float:
    """
    Highest recall over thresholds whose precision is at least `min_precision` (0 if none).

    Returns NaN when there is no positive label.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    if len(scores) == 0 or labels.sum() == 0:
        return float("nan")
    precision, recall = pr_curve(scores, labels)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def risk_metrics(scores: np.ndarray, labels: np.ndarray, fixed_precisions: list[float]) -> dict[str, float]:
    """
    AP plus recall at each fixed precision, and the counts.

    Returns:
        {"ap", "recall@p0.80", ..., "n", "n_pos"}.
    """
    metrics = {"ap": average_precision(scores, labels), "n": float(len(scores)), "n_pos": float(np.sum(labels))}
    for precision in fixed_precisions:
        metrics[f"recall@p{precision:.2f}"] = recall_at_precision(scores, labels, precision)
    return metrics


def risk_metrics_by_group(table: pd.DataFrame, group_column: str, fixed_precisions: list[float]) -> pd.DataFrame:
    """
    `risk_metrics` per value of `group_column` (e.g. scenario_type) plus an "all" row.

    Args:
        table: DataFrame with columns score, label, and `group_column`.

    Returns:
        DataFrame indexed by group value.
    """
    rows = {"all": risk_metrics(table.score.to_numpy(), table.label.to_numpy(), fixed_precisions)}
    for value, group in table.groupby(group_column):
        rows[str(value)] = risk_metrics(group.score.to_numpy(), group.label.to_numpy(), fixed_precisions)
    return pd.DataFrame.from_dict(rows, orient="index")
