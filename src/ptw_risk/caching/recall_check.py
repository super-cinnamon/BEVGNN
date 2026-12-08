"""
recall_check.py

Stage 2 checkpoint (spec §14, §17): graph recall of risky pairs, i.e. the fraction of
risky ground-truth pairs that received an edge, summed over cached graphs (fields
n_risky_gt / n_risky_covered written by graphs/label_transfer.py). Misses come from
undetected agents as well as from the edge rule.

Inputs : list of labelled Data
Outputs: recall in [0, 1]; pass / fail against caching.yaml: risky_recall_min
Used by: caching/stage2.py, evaluation/graph_recall.py
"""
from __future__ import annotations

from torch_geometric.data import Data

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def graph_recall(graphs: list[Data]) -> float:
    """
    Fraction of risky ground-truth pairs covered by an edge (1.0 when there are none).
    """
    total = sum(int(g.n_risky_gt.sum()) for g in graphs)
    covered = sum(int(g.n_risky_covered.sum()) for g in graphs)
    return 1.0 if total == 0 else covered / total


def check_graph_recall(graphs: list[Data], min_recall: float, label: str) -> bool:
    """
    Log the recall and whether it reaches the checkpoint threshold.

    Args:
        graphs:     labelled graphs.
        min_recall: threshold (caching.yaml: risky_recall_min).
        label:      name for the log line (e.g. "cube4/future_closeness").

    Returns:
        True if recall >= min_recall.
    """
    recall = graph_recall(graphs)
    passed = recall >= min_recall
    level = log.info if passed else log.warning
    level("graph recall of risky pairs [%s]: %.4f (min %.4f) -> %s", label, recall, min_recall,
          "pass" if passed else "FAIL")
    return passed
