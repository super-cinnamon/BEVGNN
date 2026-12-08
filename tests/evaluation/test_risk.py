"""Tests for evaluation/risk.py (hand-computed AP and recall at precision)."""
import math

import numpy as np
import pandas as pd

from ptw_risk.evaluation.risk import average_precision, recall_at_precision, risk_metrics_by_group

SCORES = np.array([0.9, 0.8, 0.7, 0.6])
LABELS = np.array([1, 0, 1, 0])


def test_average_precision_hand_computed():
    # P/R after each prediction: (1, .5), (.5, .5), (2/3, 1), (.5, 1) -> AP = .5 * 1 + .5 * 2/3.
    assert math.isclose(average_precision(SCORES, LABELS), 0.5 + 0.5 * 2 / 3)


def test_ties_are_one_threshold():
    # Both predictions share one score: a single point P = 0.5, R = 1.
    assert math.isclose(average_precision(np.array([0.5, 0.5]), np.array([1, 0])), 0.5)


def test_recall_at_precision():
    assert recall_at_precision(SCORES, LABELS, 0.6) == 1.0
    assert recall_at_precision(SCORES, LABELS, 0.9) == 0.5
    assert recall_at_precision(np.array([0.9, 0.1]), np.array([0, 1]), 0.9) == 0.0
    assert math.isnan(average_precision(SCORES, np.zeros(4)))


def test_by_group():
    table = pd.DataFrame({"score": SCORES, "label": LABELS, "scenario_type": ["a", "a", "b", "b"]})
    result = risk_metrics_by_group(table, "scenario_type", [0.5])
    assert result.loc["a", "ap"] == 1.0 and result.loc["b", "ap"] == 1.0 and result.loc["all", "n"] == 4
