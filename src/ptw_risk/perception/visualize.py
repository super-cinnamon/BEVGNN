"""
visualize.py

What a Stage 1 checkpoint sees, on fixed held-out frames: detection and map metrics, and
per-frame figures (360 image with detections, map prediction vs ground truth, top-down
boxes). Pure functions; scripts/viz_perception.py drives them and logs to wandb.

Detection matching is class-agnostic, by centre distance in the ground plane (nuScenes
style), greedy in confidence order.

Inputs : FrameQueries (model output) and Stage1Sample (targets, map labels, views)
Outputs: metric dicts, matplotlib figures
Used by: scripts/viz_perception.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ptw_risk.common.records import BOX_COS, BOX_L, BOX_SIN, BOX_W, BOX_X, BOX_Y

# Thresholds of the detection breakdown: nuScenes centre distances (m) and BEV box IoUs.
DIST_THRESHOLDS_M = (0.5, 1.0, 2.0, 4.0)
IOU_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)

# Map class colours (dataset/bev_map.yaml order; the ignore index is drawn dark grey).
MAP_COLOURS = {
    "driveable": (0.55, 0.55, 0.58),
    "road_line": (0.98, 0.85, 0.20),
    "road_edge": (0.85, 0.25, 0.20),
    "crosswalk": (0.95, 0.95, 0.95),
    "walkway": (0.80, 0.65, 0.45),
    "background": (0.08, 0.08, 0.10),
}
IGNORE_COLOUR = (0.25, 0.25, 0.28)
GT_COLOUR, PRED_COLOUR = "#2ecc71", "#e74c3c"


@dataclass
class FrameDetections:
    """Ground truth and predictions of one frame, ego frame, in our box layout."""

    gt_boxes: np.ndarray      # [G, 10]
    gt_labels: np.ndarray     # [G]
    pred_boxes: np.ndarray    # [P, 10]
    pred_labels: np.ndarray   # [P]
    pred_conf: np.ndarray     # [P]


def frame_detections(gt_boxes: np.ndarray, gt_labels: np.ndarray, gt_is_ego: np.ndarray, pred_boxes: np.ndarray,
                     class_logits: np.ndarray, conf: np.ndarray, range_m: float, min_conf: float) -> FrameDetections:
    """
    Keep ground truth (minus the ego) and predictions inside +-range_m; drop predictions below `min_conf`.

    Args:
        gt_boxes, gt_labels, gt_is_ego: targets [G, 10], [G], [G].
        pred_boxes, class_logits, conf: model output [Q, 10], [Q, C], [Q].
        range_m: detection range (square, ego-centred).
        min_conf: confidence floor for predictions.
    """
    def inside(boxes: np.ndarray) -> np.ndarray:
        return (np.abs(boxes[:, BOX_X]) <= range_m) & (np.abs(boxes[:, BOX_Y]) <= range_m)

    keep_gt = inside(gt_boxes) & ~gt_is_ego.astype(bool)
    keep_pred = inside(pred_boxes) & (conf >= min_conf)
    return FrameDetections(gt_boxes[keep_gt], gt_labels[keep_gt], pred_boxes[keep_pred],
                           class_logits[keep_pred].argmax(axis=-1), conf[keep_pred])


def match_frame(det: FrameDetections, max_dist_m: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Greedy class-agnostic matching by centre distance, highest confidence first.

    Returns:
        pred_to_gt [P] (index of the matched ground truth or -1), in the original prediction order;
        order [P], the indices of predictions sorted by decreasing confidence.
    """
    order = np.argsort(-det.pred_conf, kind="stable")
    pred_to_gt = np.full(len(det.pred_conf), -1, dtype=np.int64)
    if len(det.gt_boxes) == 0 or len(order) == 0:
        return pred_to_gt, order
    dist = np.hypot(det.pred_boxes[:, None, BOX_X] - det.gt_boxes[None, :, BOX_X],
                    det.pred_boxes[:, None, BOX_Y] - det.gt_boxes[None, :, BOX_Y])
    taken = np.zeros(len(det.gt_boxes), dtype=bool)
    for p in order:
        candidates = np.where(~taken & (dist[p] <= max_dist_m))[0]
        if len(candidates):
            g = candidates[np.argmin(dist[p, candidates])]
            pred_to_gt[p], taken[g] = g, True
    return pred_to_gt, order


def bev_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    [A, B] rotated ground-plane (bird's-eye) IoU between two box sets; pairs whose
    circumscribed circles do not touch are 0 without a polygon test.
    """
    from shapely.geometry import Polygon

    out = np.zeros((len(a), len(b)))
    if len(a) == 0 or len(b) == 0:
        return out
    radius_a = np.hypot(a[:, BOX_L], a[:, BOX_W]) / 2.0
    radius_b = np.hypot(b[:, BOX_L], b[:, BOX_W]) / 2.0
    dist = np.hypot(a[:, None, BOX_X] - b[None, :, BOX_X], a[:, None, BOX_Y] - b[None, :, BOX_Y])
    near = dist < radius_a[:, None] + radius_b[None, :]
    poly_a = {i: Polygon(box_footprint(a[i])) for i in np.unique(np.where(near)[0])}
    poly_b = {j: Polygon(box_footprint(b[j])) for j in np.unique(np.where(near)[1])}
    for i, j in zip(*np.where(near)):
        inter = poly_a[i].intersection(poly_b[j]).area
        union = poly_a[i].area + poly_b[j].area - inter
        out[i, j] = inter / union if union > 0 else 0.0
    return out


def match_frame_iou(det: FrameDetections, min_iou: float, iou: np.ndarray | None = None) -> np.ndarray:
    """
    Greedy class-agnostic matching by BEV box IoU, highest confidence first.

    Args:
        det: the frame's detections.
        min_iou: smallest IoU that counts as a match.
        iou: precomputed [P, G] IoU matrix (computed when None).

    Returns:
        pred_to_gt [P]: index of the matched ground truth, or -1.
    """
    iou = bev_iou_matrix(det.pred_boxes, det.gt_boxes) if iou is None else iou
    pred_to_gt = np.full(len(det.pred_conf), -1, dtype=np.int64)
    if iou.size == 0:
        return pred_to_gt
    taken = np.zeros(iou.shape[1], dtype=bool)
    for p in np.argsort(-det.pred_conf, kind="stable"):
        scores = np.where(taken, -1.0, iou[p])
        g = int(np.argmax(scores))
        if scores[g] >= min_iou:
            pred_to_gt[p], taken[g] = g, True
    return pred_to_gt


def pr_curve(conf: np.ndarray, is_tp: np.ndarray, num_gt: int) -> tuple[np.ndarray, np.ndarray]:
    """(recall, precision) of a ranked list, precision made monotone (the AP envelope)."""
    if num_gt == 0 or len(conf) == 0:
        return np.zeros(1), np.ones(1)
    order = np.argsort(-conf, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    precision = np.maximum.accumulate((tp / np.maximum(tp + fp, 1))[::-1])[::-1]
    return np.concatenate([[0.0], tp / num_gt]), np.concatenate([[precision[0]], precision])


def yaw_of(boxes: np.ndarray) -> np.ndarray:
    """Heading angle (rad) of boxes."""
    return np.arctan2(boxes[:, BOX_SIN], boxes[:, BOX_COS])


def detection_breakdown(frames: list[FrameDetections], class_names: list[str], score_thresh: float,
                        match_m: float = 2.0) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    The detailed detection view, beyond `detection_metrics`.

    Returns:
        metrics:
          ap_dist_<d>  : class-agnostic AP with a centre-distance match at d metres (DIST_THRESHOLDS_M);
          ap_iou_<t>   : class-agnostic AP with a BEV box-IoU match at t (IOU_THRESHOLDS);
          map_dist / map_iou: mean of those over thresholds;
          iou_matched  : mean BEV IoU of predictions matched at `match_m` (above `score_thresh`);
          iou_best_gt  : mean over ground-truth boxes of the best IoU any prediction above `score_thresh` reaches;
          translation_err_m / scale_err / orientation_err_rad: nuScenes-style errors of those matches
                         (centre distance, 1 - IoU of the size-aligned boxes, absolute yaw difference);
          class_ap/<name>: class-aware AP at `match_m` for classes with ground truth.
        curves: name -> (recall, precision) for every distance and IoU threshold.
    """
    per_frame = []
    for det in frames:
        per_frame.append((det, bev_iou_matrix(det.pred_boxes, det.gt_boxes)))
    num_gt = sum(len(det.gt_boxes) for det in frames)
    conf = np.concatenate([det.pred_conf for det in frames]) if frames else np.zeros(0)
    metrics: dict[str, float] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def score(name: str, is_tp: np.ndarray) -> float:
        curves[name] = pr_curve(conf, is_tp, num_gt)
        return average_precision(conf, is_tp, num_gt)

    for d in DIST_THRESHOLDS_M:
        tp = np.concatenate([match_frame(det, d)[0] >= 0 for det in frames]) if frames else np.zeros(0, bool)
        metrics[f"ap_dist_{d:g}m"] = score(f"dist {d:g} m", tp)
    for t in IOU_THRESHOLDS:
        tp = np.concatenate([match_frame_iou(det, t, iou) >= 0 for det, iou in per_frame]) if frames \
            else np.zeros(0, bool)
        metrics[f"ap_iou_{t:g}"] = score(f"IoU {t:g}", tp)
    metrics["map_dist"] = float(np.nanmean([metrics[f"ap_dist_{d:g}m"] for d in DIST_THRESHOLDS_M]))
    metrics["map_iou"] = float(np.nanmean([metrics[f"ap_iou_{t:g}"] for t in IOU_THRESHOLDS]))

    matched_iou, best_iou, trans, scale, orient = [], [], [], [], []
    for det, iou in per_frame:
        above = det.pred_conf >= score_thresh
        if len(det.gt_boxes):
            best = iou[above].max(axis=0) if above.any() else np.zeros(len(det.gt_boxes))
            best_iou.append(best)
        pred_to_gt, _ = match_frame(det, match_m)
        sel = np.where((pred_to_gt >= 0) & above)[0]
        if len(sel) == 0:
            continue
        p, g = det.pred_boxes[sel], det.gt_boxes[pred_to_gt[sel]]
        matched_iou.append(iou[sel, pred_to_gt[sel]])
        trans.append(np.hypot(p[:, BOX_X] - g[:, BOX_X], p[:, BOX_Y] - g[:, BOX_Y]))
        inter = np.minimum(p[:, BOX_L], g[:, BOX_L]) * np.minimum(p[:, BOX_W], g[:, BOX_W])
        union = p[:, BOX_L] * p[:, BOX_W] + g[:, BOX_L] * g[:, BOX_W] - inter
        scale.append(1.0 - inter / np.maximum(union, 1e-9))
        diff = np.abs(yaw_of(p) - yaw_of(g)) % (2 * np.pi)
        orient.append(np.minimum(diff, 2 * np.pi - diff))

    def mean(parts: list[np.ndarray]) -> float:
        return float(np.concatenate(parts).mean()) if parts and sum(len(x) for x in parts) else float("nan")

    metrics.update(iou_matched=mean(matched_iou), iou_best_gt=mean(best_iou), translation_err_m=mean(trans),
                   scale_err=mean(scale), orientation_err_rad=mean(orient))

    for c, name in enumerate(class_names):
        sub = [FrameDetections(det.gt_boxes[det.gt_labels == c], det.gt_labels[det.gt_labels == c],
                               det.pred_boxes[det.pred_labels == c], det.pred_labels[det.pred_labels == c],
                               det.pred_conf[det.pred_labels == c]) for det in frames]
        n_gt = sum(len(det.gt_boxes) for det in sub)
        if n_gt == 0:
            continue
        c_conf = np.concatenate([det.pred_conf for det in sub])
        c_tp = np.concatenate([match_frame(det, match_m)[0] >= 0 for det in sub])
        metrics[f"class_ap/{name}"] = average_precision(c_conf, c_tp, n_gt)
    return metrics, curves


def average_precision(conf: np.ndarray, is_tp: np.ndarray, num_gt: int) -> float:
    """All-point interpolated AP of a ranked list (nan when there is no ground truth)."""
    if num_gt == 0:
        return float("nan")
    if len(conf) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate([[0.0], recall])
    return float(np.sum((recall[1:] - recall[:-1]) * precision))


def detection_metrics(frames: list[FrameDetections], max_dist_m: float, score_thresh: float) -> dict[str, float]:
    """
    Class-agnostic detection metrics over frames.

    Returns:
        ap: AP at `max_dist_m` centre distance; precision / recall at `score_thresh`;
        class_acc: class accuracy of matched predictions above `score_thresh`;
        pred_per_frame / gt_per_frame: mean counts (predictions above `score_thresh`).
    """
    all_conf, all_tp, num_gt = [], [], 0
    tp_at, fp_at, correct_cls, n_pred_at = 0, 0, 0, 0
    for det in frames:
        pred_to_gt, _ = match_frame(det, max_dist_m)
        tp = pred_to_gt >= 0
        all_conf.append(det.pred_conf)
        all_tp.append(tp)
        num_gt += len(det.gt_boxes)
        above = det.pred_conf >= score_thresh
        n_pred_at += int(above.sum())
        tp_at += int((tp & above).sum())
        fp_at += int((~tp & above).sum())
        matched = tp & above
        correct_cls += int((det.pred_labels[matched] == det.gt_labels[pred_to_gt[matched]]).sum())
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
    is_tp = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    n = max(len(frames), 1)
    return {
        "ap": average_precision(conf, is_tp, num_gt),
        "precision": tp_at / max(tp_at + fp_at, 1),
        "recall": tp_at / max(num_gt, 1),
        "class_acc": correct_cls / max(tp_at, 1),
        "pred_per_frame": n_pred_at / n,
        "gt_per_frame": num_gt / n,
    }


def map_confusion(pred: np.ndarray, labels: np.ndarray, num_classes: int, ignore_index: int) -> np.ndarray:
    """[num_classes, num_classes] confusion counts (rows = ground truth) over valid cells."""
    valid = labels != ignore_index
    index = labels[valid].astype(np.int64) * num_classes + pred[valid].astype(np.int64)
    return np.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def map_ious(confusion: np.ndarray, class_names: list[str]) -> dict[str, float]:
    """Per-class IoU and mIoU (classes absent from both ground truth and prediction are nan / skipped)."""
    inter = np.diag(confusion).astype(np.float64)
    union = confusion.sum(0) + confusion.sum(1) - inter
    ious = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    out = {f"iou_{name}": float(iou) for name, iou in zip(class_names, ious)}
    out["miou"] = float(np.nanmean(ious)) if np.isfinite(ious).any() else float("nan")
    return out


def map_class_stats(confusion: np.ndarray, class_names: list[str]) -> dict[str, float]:
    """Per-class precision and recall of the map, pixel accuracy, and each class's share of ground truth."""
    tp = np.diag(confusion).astype(np.float64)
    gt, pred, total = confusion.sum(1), confusion.sum(0), max(confusion.sum(), 1)
    out: dict[str, float] = {"pixel_acc": float(tp.sum() / total)}
    for i, name in enumerate(class_names):
        out[f"precision_{name}"] = float(tp[i] / pred[i]) if pred[i] else float("nan")
        out[f"recall_{name}"] = float(tp[i] / gt[i]) if gt[i] else float("nan")
        out[f"gt_share_{name}"] = float(gt[i] / total)
    return out


def confusion_figure(confusion: np.ndarray, class_names: list[str], title: str):
    """Row-normalised map confusion matrix (rows = ground truth), with the percentage in each cell."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=80)
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the ground-truth class")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def iou_bar_figure(ious: dict[str, float], class_names: list[str], title: str):
    """Per-class map IoU as bars, with the mIoU as a line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = [ious.get(f"iou_{n}", np.nan) for n in class_names]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=80)
    bars = ax.bar(class_names, values, color=[MAP_COLOURS.get(n, (1, 0, 1)) for n in class_names],
                  edgecolor="black", linewidth=0.6)
    for bar, value in zip(bars, values):
        if np.isfinite(value):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", fontsize=9)
    ax.axhline(ious.get("miou", np.nan), color="#e74c3c", linestyle="--", label=f"mIoU {ious.get('miou', np.nan):.3f}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU")
    ax.legend(loc="upper right")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    return fig


def detection_pr_figure(curves: dict[str, tuple[np.ndarray, np.ndarray]], metrics: dict[str, float], title: str):
    """Detection precision-recall curves: left by centre distance, right by BEV IoU, AP in the legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=80, sharey=True)
    groups = ((axes[0], "dist", [f"dist {d:g} m" for d in DIST_THRESHOLDS_M],
               [f"ap_dist_{d:g}m" for d in DIST_THRESHOLDS_M], "match by centre distance"),
              (axes[1], "IoU", [f"IoU {t:g}" for t in IOU_THRESHOLDS],
               [f"ap_iou_{t:g}" for t in IOU_THRESHOLDS], "match by BEV box IoU"))
    for ax, _, names, keys, subtitle in groups:
        for name, key in zip(names, keys):
            recall, precision = curves.get(name, (np.zeros(1), np.ones(1)))
            ax.step(recall, precision, where="post", label=f"{name}: AP {metrics.get(key, np.nan):.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(subtitle)
    axes[0].set_ylabel("precision")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def figure_to_rgb(fig) -> np.ndarray:
    """[H, W, 3] uint8 array of a matplotlib figure; closes it."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def map_rgb(labels: np.ndarray, class_names: list[str], ignore_index: int) -> np.ndarray:
    """[H, W, 3] colour image of a class raster."""
    palette = np.array([MAP_COLOURS.get(name, (1.0, 0.0, 1.0)) for name in class_names])
    rgb = np.empty((*labels.shape, 3))
    rgb[:] = IGNORE_COLOUR
    valid = (labels != ignore_index) & (labels >= 0) & (labels < len(class_names))
    rgb[valid] = palette[labels[valid]]
    return rgb


def box_footprint(box: np.ndarray) -> np.ndarray:
    """[5, 2] closed ground-plane outline (x, y) of one box."""
    half_l, half_w = box[BOX_L] / 2.0, box[BOX_W] / 2.0
    corners = np.array([[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w], [half_l, half_w]])
    c, s = box[BOX_COS], box[BOX_SIN]
    rot = np.array([[c, -s], [s, c]])
    return corners @ rot.T + box[[BOX_X, BOX_Y]]


def frame_figure(image: np.ndarray, gt_uv: np.ndarray, pred_uv: np.ndarray, det: FrameDetections,
                 map_gt: np.ndarray | None, map_pred: np.ndarray, class_names: list[str], map_class_names: list[str],
                 map_extent_m: tuple[float, float, float, float], range_m: float, ignore_index: int,
                 title: str):
    """
    One figure per frame: top, the 360 image with ground-truth (green) and predicted (red)
    object centres; bottom, map ground truth | map prediction | top-down boxes.

    Args:
        image: [H, W, 3] view image.
        gt_uv, pred_uv: [G, 2], [P, 2] pixel positions (nan when not visible) in `image`.
        det: the frame's detections (filtered).
        map_gt / map_pred: [400, 200] class rasters (rows along x, row 0 = x_max; cols along y, col 0 = y_max).
        class_names / map_class_names: object and map class names.
        map_extent_m: (x_min, x_max, y_min, y_max) of the map raster.
        range_m: half-size of the top-down box plot.
        ignore_index: invalid map cell value.
        title: figure title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(16, 11), dpi=80)
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.35])
    ax_img = fig.add_subplot(grid[0, :])
    ax_img.imshow(image)
    for uv, colour, marker in ((gt_uv, GT_COLOUR, "o"), (pred_uv, PRED_COLOUR, "x")):
        ok = np.isfinite(uv).all(axis=1) if len(uv) else np.zeros(0, dtype=bool)
        ax_img.scatter(uv[ok, 0], uv[ok, 1], s=60, facecolors="none" if marker == "o" else colour,
                       edgecolors=colour if marker == "o" else None, marker=marker, linewidths=1.6)
    ax_img.set_axis_off()
    ax_img.set_title("360 view: ground-truth centres (green circles), predictions (red crosses)")

    x_min, x_max, y_min, y_max = map_extent_m
    extent = (y_max, y_min, x_min, x_max)  # left = +y (left of the ego), top = +x (forward)
    for col, (raster, name) in enumerate(((map_gt, "map ground truth"), (map_pred, "map prediction"))):
        ax = fig.add_subplot(grid[1, col])
        if raster is None:
            ax.text(0.5, 0.5, "no map labels", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.imshow(map_rgb(raster, map_class_names, ignore_index), extent=extent, interpolation="nearest")
        ax.plot(0, 0, marker="^", color="cyan", markersize=8)
        ax.set_title(name)
        ax.set_xlabel("y (m, left +)")
        ax.set_ylabel("x (m, forward +)")
    handles = [Line2D([], [], marker="s", linestyle="", color=MAP_COLOURS.get(n, (1, 0, 1)), label=n)
               for n in map_class_names]
    fig.axes[-1].legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.7)

    ax = fig.add_subplot(grid[1, 2])
    for boxes, colour in ((det.gt_boxes, GT_COLOUR), (det.pred_boxes, PRED_COLOUR)):
        for box in boxes:
            outline = box_footprint(box)
            ax.plot(outline[:, 1], outline[:, 0], color=colour, linewidth=1.2)
    for box, label, conf in zip(det.pred_boxes, det.pred_labels, det.pred_conf):
        ax.text(box[BOX_Y], box[BOX_X], f"{class_names[label][:4]} {conf:.2f}", fontsize=6, color=PRED_COLOUR)
    ax.plot(0, 0, marker="^", color="cyan", markersize=8)
    ax.set_xlim(range_m, -range_m)
    ax.set_ylim(-range_m, range_m)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(f"top-down: ground truth ({len(det.gt_boxes)}, green) vs predicted ({len(det.pred_boxes)}, red)")
    ax.set_xlabel("y (m, left +)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
