"""
ego_risk.py

Ego-centred pair risk metrics: the risky pairs that matter most to the rider.

Slices of pairs (ego frame of the sample, the ego at the origin):
- all          : every pair;
- ego          : pairs with the ego as sender or receiver;
- near_<R>m    : both agents within R metres of the ego (ego pairs included);
- ego_near_<R>m: ego pairs whose other agent is within R metres;
- ego_ring_<R>m: ego pairs (any distance) plus pairs with both agents within R metres: the
                 pairs Stage 3 learns with pair_scope "ego_ring" (model/losses.py ego_ring_mask).

Two views per slice:
- in-graph   : over the graph's labelled edges only (what Stage 3 sees): ap, recall@p;
- end-to-end : over every ground-truth risky pair of the slice, a pair missing from the
               graph (undetected agent or edge-rule miss) counting as never found:
               n_gt_risky, in_graph (share of them that got an edge), e2e_ap, e2e_recall@p.
  End-to-end is the system number: perception misses lower it, in-graph ignores them.

Agent distance is the ground-truth distance when a node is matched to a ground-truth
instance (so slices of edges and of ground-truth pairs agree) and the predicted distance
for false positives.

Inputs : pair prediction rows (evaluation/predict.py, with node geometry columns), scene
         tables agent_state / ego_state / pair_label (common/schemas.py)
Outputs: DataFrame of metrics per slice
Used by: evaluation/benchmark_report.py, training/stage3_train.py (in-graph view)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ptw_risk.common.geometry.frames import global_to_ego
from ptw_risk.caching.gt_inputs import ego_pose_of, instance_index
from ptw_risk.evaluation.risk import average_precision, recall_at_precision

KEY = ["sample_token", "sender_gt", "receiver_gt"]


def gt_agent_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Ground-truth agents of one scene with their ego-frame distance.

    Args:
        tables: {"agent_state", "ego_state"} of ONE scene.

    Returns:
        DataFrame [sample_token, gt (scene instance index), is_ego, dist_m].
    """
    agents, ego_state = tables["agent_state"], tables["ego_state"].set_index("sample_token")
    index = instance_index(agents)
    parts = []
    for sample, rows in agents.groupby("sample_token"):
        xyz = rows[["x_m", "y_m", "z_m"]].to_numpy(float).reshape(-1, 3)
        xy = global_to_ego(ego_pose_of(ego_state.loc[sample]), xyz)[:, :2]
        is_ego = rows["is_ego"].astype(bool).to_numpy()
        parts.append(pd.DataFrame({
            "sample_token": sample,
            "gt": [index[t] for t in rows["instance_token"]],
            "is_ego": is_ego,
            "dist_m": np.where(is_ego, 0.0, np.hypot(xy[:, 0], xy[:, 1])),
        }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["sample_token", "gt", "is_ego", "dist_m"])


def gt_risky_pairs(tables: dict[str, pd.DataFrame], agents: pd.DataFrame) -> pd.DataFrame:
    """
    Risky ground-truth pairs (complete future, y_conflict) of one scene with their geometry.

    Args:
        tables: {"agent_state", "pair_label"} of ONE scene.
        agents: gt_agent_table of the same scene.

    Returns:
        DataFrame [sample_token, sender_gt, receiver_gt, sender_ego, receiver_ego, sender_dist_m, receiver_dist_m].
    """
    pairs = tables["pair_label"]
    risky = pairs[pairs["future_complete"].astype(bool) & pairs["y_conflict"].astype(bool)]
    index = instance_index(tables["agent_state"])
    out = pd.DataFrame({
        "sample_token": risky["sample_token"].to_numpy(),
        "sender_gt": [index.get(t, -1) for t in risky["sender_instance"]],
        "receiver_gt": [index.get(t, -1) for t in risky["receiver_instance"]],
    })
    return attach_gt_geometry(out, agents)


def attach_gt_geometry(pairs: pd.DataFrame, agents: pd.DataFrame) -> pd.DataFrame:
    """Add sender/receiver is_ego and distance from `agents` (rows without a match keep their own values)."""
    geo = agents.set_index(["sample_token", "gt"])
    for role in ("sender", "receiver"):
        key = pd.MultiIndex.from_arrays([pairs["sample_token"], pairs[f"{role}_gt"]])
        found = geo.reindex(key)
        ok = found["dist_m"].notna().to_numpy()
        for column, source in ((f"{role}_dist_m", "dist_m"), (f"{role}_ego", "is_ego")):
            values = found[source].to_numpy()
            if column in pairs:
                pairs[column] = np.where(ok, values, pairs[column].to_numpy())
            else:
                pairs[column] = values
        pairs[f"{role}_ego"] = pairs[f"{role}_ego"].astype(bool)
    return pairs


def slice_masks(pairs: pd.DataFrame, radii_m: list[float]) -> dict[str, np.ndarray]:
    """Boolean mask per slice (see module docstring); needs *_ego and *_dist_m columns."""
    ego = (pairs["sender_ego"] | pairs["receiver_ego"]).to_numpy(bool)
    far = np.maximum(pairs["sender_dist_m"].to_numpy(float), pairs["receiver_dist_m"].to_numpy(float))
    masks = {"all": np.ones(len(pairs), bool), "ego": ego}
    for radius in radii_m:
        masks[f"near_{radius:g}m"] = far <= radius
    for radius in radii_m:
        masks[f"ego_near_{radius:g}m"] = ego & (far <= radius)
    for radius in radii_m:
        masks[f"ego_ring_{radius:g}m"] = ego | (far <= radius)
    return masks


def e2e_scores(edges: pd.DataFrame, gt: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Ranked list of one slice for the end-to-end view.

    Args:
        edges: labelled edges of the slice (score, label, KEY columns).
        gt:    risky ground-truth pairs of the slice (KEY columns).

    Returns:
        scores, labels of (risky ground-truth pairs found in the graph) + (negative edges);
        number of risky ground-truth pairs; how many of them have an edge.
    """
    positives = edges[edges["label"] == 1].groupby(KEY)["score"].max()
    found = positives.reindex(pd.MultiIndex.from_frame(gt[KEY])).dropna() if len(gt) else positives.iloc[:0]
    negatives = edges.loc[edges["label"] == 0, "score"].to_numpy()
    scores = np.concatenate([found.to_numpy(), negatives])
    labels = np.concatenate([np.ones(len(found), int), np.zeros(len(negatives), int)])
    return scores, labels, len(gt), len(found)


def e2e_average_precision(scores: np.ndarray, labels: np.ndarray, n_gt: int) -> float:
    """AP with recall measured against all `n_gt` risky pairs (missing ones are never retrieved)."""
    if n_gt == 0:
        return float("nan")
    n_found = int(labels.sum())
    return average_precision(scores, labels) * n_found / n_gt if n_found else 0.0


def e2e_recall_at_precision(scores: np.ndarray, labels: np.ndarray, n_gt: int, min_precision: float) -> float:
    """Recall at a fixed precision, against all `n_gt` risky pairs."""
    if n_gt == 0:
        return float("nan")
    n_found = int(labels.sum())
    return recall_at_precision(scores, labels, min_precision) * n_found / n_gt if n_found else 0.0


def in_graph_slice_metrics(edges: pd.DataFrame, radii_m: list[float]) -> dict[str, float]:
    """In-graph pair AP per slice ({"<slice>_pair_ap": ...}), from prediction rows alone (Stage 3 validation)."""
    out = {}
    for name, mask in slice_masks(edges, radii_m).items():
        if name == "all":
            continue
        part = edges[mask]
        out[f"{name}_pair_ap"] = average_precision(part["score"].to_numpy(), part["label"].to_numpy())
    return out


def ego_risk_metrics(edges: pd.DataFrame, gt: pd.DataFrame, radii_m: list[float],
                     fixed_precisions: list[float]) -> pd.DataFrame:
    """
    In-graph and end-to-end metrics per slice.

    Args:
        edges:  labelled edges with KEY, score, label and geometry columns (ground-truth geometry attached).
        gt:     gt_risky_pairs of the same samples.
        radii_m: near-ego radii.
        fixed_precisions: precisions for recall@p.

    Returns:
        DataFrame indexed by slice name.
    """
    edge_masks, gt_masks = slice_masks(edges, radii_m), slice_masks(gt, radii_m)
    rows = {}
    for name in edge_masks:
        part, gt_part = edges[edge_masks[name]], gt[gt_masks[name]]
        s, y = part["score"].to_numpy(), part["label"].to_numpy()
        row = {"n_edges": float(len(part)), "n_pos_edges": float(y.sum()), "ap": average_precision(s, y)}
        for p in fixed_precisions:
            row[f"recall@p{p:.2f}"] = recall_at_precision(s, y, p)
        es, ey, n_gt, n_found = e2e_scores(part, gt_part)
        row.update(n_gt_risky=float(n_gt), in_graph=n_found / n_gt if n_gt else float("nan"),
                   e2e_ap=e2e_average_precision(es, ey, n_gt))
        for p in fixed_precisions:
            row[f"e2e_recall@p{p:.2f}"] = e2e_recall_at_precision(es, ey, n_gt, p)
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")
