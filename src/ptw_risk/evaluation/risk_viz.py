"""
risk_viz.py

Visuals of Stage 3 training for wandb: precision-recall curves of the pair and scene
heads, top-down drawings of fixed validation graphs with each edge coloured by its
predicted risk, learned loss weights, and the per-scene graph recall of the cache
(Stage 2). Pure functions; training/stage3_train.py wires them into the epoch loop.

Inputs : PyG graphs (spec §13.4: pos in the ego frame, ego at the origin facing +x),
         prediction tables (evaluation/predict.py), the loss module
Outputs: matplotlib figures (as RGB arrays), metric dicts, table rows
Used by: training/stage3_train.py
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

GT_RISKY_COLOUR, ACCENT = "#2ecc71", "#3498db"


def figure_rgb(fig) -> np.ndarray:
    """Render a matplotlib figure to an [H, W, 3] uint8 array and close it."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def pyplot():
    """matplotlib.pyplot on the non-interactive backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def pr_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall at every score threshold (decreasing score)."""
    order = np.argsort(-scores, kind="stable")
    hits = labels[order] > 0
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    recall = tp / max(int(hits.sum()), 1)
    return precision, recall


def pr_figure(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], title: str):
    """
    Precision-recall curves.

    Args:
        curves: name -> (scores, labels, ap).
        title:  figure title.
    """
    plt = pyplot()
    fig, axes = plt.subplots(1, len(curves), figsize=(6 * len(curves), 4.8), dpi=80, squeeze=False)
    for ax, (name, (scores, labels, ap)) in zip(axes[0], curves.items()):
        base = float((labels > 0).mean()) if len(labels) else float("nan")
        if len(scores) and (labels > 0).any():
            precision, recall = pr_points(scores, labels)
            ax.plot(recall, precision, color=ACCENT, linewidth=1.8, label=f"AP {ap:.3f}")
        ax.axhline(base, color="grey", linestyle="--", linewidth=1, label=f"base rate {base:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(f"{name} ({int((labels > 0).sum())} positive / {len(labels)})")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def graph_figure(graph: Any, pair_scores: np.ndarray, scene_score: float, title: str, range_m: float = 55.0,
                 scope: np.ndarray | None = None):
    """
    Top-down drawing of one graph: agents as dots (ego = triangle), every edge coloured by
    its predicted risk; ground-truth risky edges are underlaid in thick green. With `scope`
    (bool [E], the pairs Stage 3 learns), out-of-scope edges are drawn thin grey and never green.

    Args:
        graph: PyG Data with pos [N, 2] (ego frame), edge_index [2, E], y_pair [E], is_ego,
               n_risky_gt / n_risky_covered, y_scene.
        pair_scores: [E] predicted risk probabilities.
        scene_score: predicted scene risk probability.
        title: figure title prefix.
        range_m: half-size of the plotted square.
        scope: optional [E] bool mask of the edges in the learned pair scope.
    """
    plt = pyplot()
    from matplotlib import cm, colormaps
    from matplotlib.colors import Normalize

    pos = graph.pos.cpu().numpy()
    send, recv = graph.edge_index.cpu().numpy()
    y_pair = graph.y_pair.cpu().numpy()
    is_ego = graph.is_ego.cpu().numpy().astype(bool)
    cmap, norm = colormaps["inferno_r"], Normalize(0.0, 1.0)
    in_scope = np.ones(len(y_pair), bool) if scope is None else np.asarray(scope, bool)

    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=80)
    for e in np.where(~in_scope)[0]:
        ax.plot(pos[[send[e], recv[e]], 1], pos[[send[e], recv[e]], 0], color="#bbbbbb", linewidth=0.5,
                alpha=0.5, zorder=1)
    for e in np.where((y_pair > 0) & in_scope)[0]:
        ax.plot(pos[[send[e], recv[e]], 1], pos[[send[e], recv[e]], 0], color=GT_RISKY_COLOUR, linewidth=6,
                alpha=0.45, solid_capstyle="round", zorder=1)
    order = np.argsort(pair_scores)
    for e in order[in_scope[order]]:
        ax.plot(pos[[send[e], recv[e]], 1], pos[[send[e], recv[e]], 0], color=cmap(norm(pair_scores[e])),
                linewidth=0.6 + 2.4 * float(pair_scores[e]), alpha=0.35 + 0.65 * float(pair_scores[e]), zorder=2)
    ax.scatter(pos[~is_ego, 1], pos[~is_ego, 0], s=22, color="#34495e", zorder=3)
    ax.scatter(pos[is_ego, 1], pos[is_ego, 0], s=120, marker="^", color="cyan", edgecolors="black", zorder=4)
    ax.set_xlim(range_m, -range_m)
    ax.set_ylim(-range_m, range_m)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("y (m, left +)")
    ax.set_ylabel("x (m, forward +)")
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.04, label="predicted pair risk")
    risky_gt = int(graph.n_risky_gt.sum()) if hasattr(graph, "n_risky_gt") else -1
    covered = int(graph.n_risky_covered.sum()) if hasattr(graph, "n_risky_covered") else -1
    scene_label = int(graph.y_scene.view(-1)[0]) if hasattr(graph, "y_scene") else -1
    scope_note = "" if scope is None else f" in ego scope (grey: {int((~in_scope).sum())} out of scope)"
    ax.set_title(f"{title}\nscene risk {scene_score:.2f} (label {scene_label}) | {int(in_scope.sum())} edges, "
                 f"{int(((y_pair > 0) & in_scope).sum())} risky (green){scope_note}\n"
                 f"all risky pairs in graph {covered}/{risky_gt}", fontsize=9)
    fig.tight_layout()
    return fig


def pick_graphs(graphs: list, count: int) -> list[int]:
    """
    Indices of `count` graphs to draw every epoch: from distinct scenes when possible,
    preferring those with the most risky edges, then the most edges.
    """
    ranked = sorted(range(len(graphs)), key=lambda i: (int((graphs[i].y_pair > 0).sum()), graphs[i].edge_index.shape[1]),
                    reverse=True)
    chosen, scenes = [], set()
    for i in ranked:
        if graphs[i].scene_token not in scenes:
            chosen.append(i)
            scenes.add(graphs[i].scene_token)
        if len(chosen) == count:
            return chosen
    return (chosen + [i for i in ranked if i not in chosen])[:count]


def recall_rows(graphs_by_split: dict[str, list], scene_names: dict[str, str]) -> list[list]:
    """
    Per-scene graph recall of risky pairs (Stage 2): [split, scene, risky pairs, in graph, recall, frames].

    Args:
        graphs_by_split: split -> graphs.
        scene_names: scene token -> scene name (token shown when missing).
    """
    rows = []
    for split, graphs in graphs_by_split.items():
        totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for graph in graphs:
            entry = totals[graph.scene_token]
            entry[0] += int(graph.n_risky_gt.sum())
            entry[1] += int(graph.n_risky_covered.sum())
            entry[2] += 1
        for token, (gt, covered, frames) in sorted(totals.items()):
            rows.append([split, scene_names.get(token, token), gt, covered,
                         covered / gt if gt else float("nan"), frames])
    return rows


def loss_weight_metrics(loss_module: Any) -> dict[str, float]:
    """Learned uncertainty weights (log-variance s_k and weight exp(-s_k)) per task; empty when fixed."""
    weighting = getattr(loss_module, "weighting", None)
    if weighting is None:
        return {}
    log_vars = weighting.log_vars.detach().cpu().numpy()
    out = {}
    for task, s in zip(weighting.tasks, log_vars):
        out[f"loss_weights/log_var_{task}"] = float(s)
        out[f"loss_weights/weight_{task}"] = float(np.exp(-s))
    return out
