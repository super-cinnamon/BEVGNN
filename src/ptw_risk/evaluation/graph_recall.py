"""
graph_recall.py

Graph recall (spec §14, §17): fraction of ground-truth risky pairs that received an edge
in the built graph. A pair is (sample_token, sender ground-truth instance, receiver
ground-truth instance); edges touching false-positive nodes (gt_instance = -1) never cover
a ground-truth pair. Risky pairs whose agents were not detected at all count as misses.

Inputs : PyG Data (edge_index [2, E], gt_instance [N], sample_token), set of risky pairs
Outputs: recall in [0, 1] (NaN if there is no risky pair) and the missed pairs
Used by: caching/ checkpoint after Stage 2, evaluation/benchmark_report.py
"""
from __future__ import annotations

from typing import Iterable

Pair = tuple[str, int, int]


def edge_gt_pairs(graph) -> set[Pair]:
    """Directed ground-truth pairs (sample, sender_gt, receiver_gt) covered by a graph's edges."""
    sender, receiver = graph.edge_index
    gt = graph.gt_instance
    pairs = set()
    for j, i in zip(gt[sender].tolist(), gt[receiver].tolist()):
        if j >= 0 and i >= 0:
            pairs.add((graph.sample_token, j, i))
    return pairs


def covered(pair: Pair, edges: set[Pair], directed: bool) -> bool:
    """True if the pair (or, when undirected, its reverse) is an edge."""
    sample, sender, receiver = pair
    return pair in edges or (not directed and (sample, receiver, sender) in edges)


def graph_recall(graphs: Iterable, risky_pairs: set[Pair], directed: bool) -> tuple[float, list[Pair]]:
    """
    Recall of risky pairs over a set of graphs.

    Args:
        graphs:      PyG Data objects (one per sample).
        risky_pairs: ground-truth risky pairs (e.g. y_conflict from the pair_label table).
        directed:    if False an edge in either direction covers a pair.

    Returns:
        (recall, missed pairs sorted).
    """
    edges: set[Pair] = set()
    for graph in graphs:
        edges |= edge_gt_pairs(graph)
    missed = sorted(p for p in risky_pairs if not covered(p, edges, directed))
    if not risky_pairs:
        return float("nan"), missed
    return 1.0 - len(missed) / len(risky_pairs), missed
