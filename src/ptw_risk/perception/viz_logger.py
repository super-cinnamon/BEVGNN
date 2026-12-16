"""
viz_logger.py

What a Stage 1 model sees, on fixed held-out keyframes, as wandb-ready metrics and figures:
  - det/*  : class-agnostic detection AP (2 m centre distance), precision / recall at the
             score threshold, class accuracy; AP at several centre distances and BEV box-IoU
             thresholds, mean IoU of matched boxes, best IoU per ground-truth box,
             translation / scale / orientation errors; det_class/ap_<class>: class-aware AP;
  - map/*  : per-class IoU, precision, recall and ground-truth share; mIoU; pixel accuracy;
  - plots/ : detection precision-recall curves, map confusion matrix, per-class IoU bars;
  - curves/: every IoU / AP family over epochs as one multi-line chart each (start included);
  - frames/: one figure per drawn frame (360 view with centres, map GT vs prediction,
             top-down boxes); frames_progress: every drawn frame at every epoch, one table.

TrainingViz scores the training model itself at the start and after every epoch and returns
the dict to log in the training run (one wandb run per training). scripts/viz_perception.py
uses the same classes to score saved checkpoints.

Inputs : PerceptionBundle (+ query tap), Stage 1 config, dataset tables of the chosen split
Outputs: dicts of scalars, wandb images, tables and charts
Used by: perception/train_stage1.py (through run_stage1.py), scripts/viz_perception.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ptw_risk.common.config import load_paths
from ptw_risk.common.dataset_config import load_bev_map, load_categories
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import BOX_X, BOX_Y, BOX_Z
from ptw_risk.export.file_layout import SPLITS_FILE
from ptw_risk.perception.camera_models import project
from ptw_risk.perception.config_schema import load_qwen_drive_config, load_stage1_config
from ptw_risk.perception.dataset import TableSource, load_tables, tables_for_scenes
from ptw_risk.perception.extract_queries import extract_frame_queries, install_query_tap
from ptw_risk.perception.format_views import make_carla_view_provider, make_map_provider
from ptw_risk.perception.official_forward import frame_inputs
from ptw_risk.perception.visualize import (
    DIST_THRESHOLDS_M,
    IOU_THRESHOLDS,
    confusion_figure,
    detection_breakdown,
    detection_metrics,
    detection_pr_figure,
    figure_to_rgb,
    frame_detections,
    frame_figure,
    iou_bar_figure,
    map_class_stats,
    map_confusion,
    map_ious,
)
from ptw_risk.training.graph_dataset import split_scenes

log = get_logger(__name__)

MAP_IGNORE_INDEX = -1  # same value as train_stage1.MAP_IGNORE_INDEX (not imported: avoids a cycle)


@dataclass(frozen=True)
class VizSettings:
    """What is scored (field names match the options of scripts/viz_perception.py)."""

    format: str
    config: str = "perception/stage1.yaml"   # Stage 1 config (keyframe period)
    split: str = "test"
    frames: int = 60                         # keyframes scored each time
    images: int = 6                          # of those, frames drawn
    range_m: float = 51.2                    # detection range (square)
    match_m: float = 2.0                     # centre distance for a match
    score_thresh: float = 0.3
    splits_file: str = SPLITS_FILE           # in paths.data_root


class Viewer:
    """
    Model, fixed frames and metadata; `evaluate` scores the currently loaded weights.

    Args:
        args:   VizSettings (or the script's argparse namespace: same field names).
        bundle: optional PerceptionBundle to score (the training model); loaded when None.
        tap:    query tap already installed on `bundle` (training installs one); a new one when None.
    """

    def __init__(self, args: Any, bundle: Any = None, tap: Any = None) -> None:
        from ptw_risk.formats.virtual_sensors import load_views
        from ptw_risk.perception.load_model import load_perception
        from ptw_risk.perception.run_stage1 import carla_vocab

        self.args = args
        paths, self.qcfg = load_paths(), load_qwen_drive_config()
        s1cfg = load_stage1_config(args.config)
        categories = load_categories()
        self.class_names = categories.names()
        bev = load_bev_map()
        self.map_classes = list(bev.classes)
        self.map_extent = (*bev.x_range_m, *bev.y_range_m)
        views = load_views(args.format, self.qcfg.data.condition)
        splits_file = getattr(args, "splits_file", SPLITS_FILE)
        scenes = set(split_scenes(Path(paths.data_root) / splits_file, args.split))
        tables = tables_for_scenes(load_tables(Path(paths.data_root) / self.qcfg.data.carla_tables_subdir), scenes)
        self.source = TableSource("carla", tables, carla_vocab(categories, self.qcfg),
                                  make_carla_view_provider(tables, views, paths.data_root, self.qcfg.data,
                                                           self.qcfg.processor_max_pixels),
                                  make_map_provider(paths.data_root, self.qcfg.data, MAP_IGNORE_INDEX),
                                  s1cfg.keyframe_every, self.qcfg.data.gt_min_visible_px)
        self.indices = np.unique(np.linspace(0, len(self.source) - 1, args.frames).round().astype(int))
        step = max(len(self.indices) // max(args.images, 1), 1)
        self.image_indices = set(self.indices[::step][: args.images].tolist())
        self.scene_of = {r["token"]: tables["scene"][r["scene_token"]]["name"] for r in tables["sample"].values()}
        self.bundle = bundle if bundle is not None else load_perception(
            paths, self.qcfg, self.class_names, (views[0].width_px, views[0].height_px))
        self.tap = tap if tap is not None else install_query_tap(self.bundle.model, self.qcfg)
        log.info("%d %s keyframes scored per checkpoint, %d drawn", len(self.indices), args.split,
                 len(self.image_indices))

    def evaluate(self, label: str) -> dict:
        """Metrics and figures of the loaded weights (wandb-ready dict)."""

        self.bundle.model.eval()
        with torch.no_grad():
            try:
                return self._evaluate(label)
            finally:
                self.tap.captured.clear()

    def _evaluate(self, label: str) -> dict:
        """evaluate() body (no grad)."""
        import wandb

        args, dets, confusion, images = self.args, [], 0, {}
        self.last_frames = []
        for index in self.indices:
            sample = self.source.load(int(index))
            inputs, img_metas = frame_inputs(self.bundle, sample, self.qcfg, self.qcfg.device)
            fq = extract_frame_queries(lambda i=inputs, m=img_metas: self.bundle.model.infer(i, m), self.tap,
                                       sample.sample_token, len(self.class_names), self.map_classes, self.qcfg)
            t = sample.targets
            det = frame_detections(t.boxes.numpy(), t.labels.numpy(), t.is_ego.numpy(), fq.boxes, fq.class_logits,
                                   fq.conf, args.range_m, min_conf=0.05)
            dets.append(det)
            map_pred = fq.map_probs.argmax(axis=0)
            if sample.map_labels is not None:
                confusion = confusion + map_confusion(map_pred, sample.map_labels, len(self.map_classes),
                                                      MAP_IGNORE_INDEX)
            if int(index) in self.image_indices:
                rgb = self.draw(sample, det, map_pred, label)
                self.last_frames.append(rgb)
                images[f"frames/{len(images)}"] = wandb.Image(rgb)
        out = {f"det/{k}": v for k, v in detection_metrics(dets, args.match_m, args.score_thresh).items()}
        breakdown, curves = detection_breakdown(dets, self.class_names, args.score_thresh, args.match_m)
        for k, v in breakdown.items():
            out[f"det_class/ap_{k.split('/', 1)[1]}" if k.startswith("class_ap/") else f"det/{k}"] = v
        images["plots/det_pr_curves"] = wandb.Image(figure_to_rgb(detection_pr_figure(
            curves, breakdown, f"{label}: detection precision-recall ({len(dets)} {args.split} frames)")))
        if not np.isscalar(confusion):
            ious = map_ious(confusion, self.map_classes)
            out.update({f"map/{k}": v for k, v in ious.items()})
            out.update({f"map/{k}": v for k, v in map_class_stats(confusion, self.map_classes).items()})
            images["plots/map_confusion"] = wandb.Image(figure_to_rgb(confusion_figure(
                confusion, self.map_classes, f"{label}: BEV map confusion (% of each ground-truth class)")))
            images["plots/map_iou_bars"] = wandb.Image(figure_to_rgb(iou_bar_figure(
                ious, self.map_classes, f"{label}: BEV map IoU per class")))
        return {**out, **images}

    def draw(self, sample, det, map_pred: np.ndarray, label: str) -> np.ndarray:
        """RGB array of one frame's figure."""
        from PIL import Image

        view = sample.views[0]
        image = np.asarray(Image.open(view.image_path).convert("RGB"))
        scale = np.array([image.shape[1] / view.camera.width_px, image.shape[0] / view.camera.height_px])
        shown = det.pred_conf >= self.args.score_thresh
        shown_det = type(det)(det.gt_boxes, det.gt_labels, det.pred_boxes[shown], det.pred_labels[shown],
                              det.pred_conf[shown])

        def pixels(boxes: np.ndarray) -> np.ndarray:
            if len(boxes) == 0:
                return np.zeros((0, 2))
            u, v, _, ok = project(torch.as_tensor(boxes[:, [BOX_X, BOX_Y, BOX_Z]], dtype=torch.float32), view.camera)
            uv = torch.stack([u, v], dim=-1).numpy() * scale
            uv[~ok.numpy()] = np.nan
            return uv

        scene = self.scene_of.get(sample.sample_token, "?")
        fig = frame_figure(image, pixels(shown_det.gt_boxes), pixels(shown_det.pred_boxes), shown_det,
                           sample.map_labels, map_pred, self.class_names, self.map_classes, self.map_extent,
                           self.args.range_m, MAP_IGNORE_INDEX,
                           f"{label} | {scene} | {sample.sample_token[:8]} | predictions with conf >= "
                           f"{self.args.score_thresh}")
        return figure_to_rgb(fig)



class History:
    """Scalars of every checkpoint so far, drawn as multi-line 'over epochs' charts."""

    def __init__(self, map_classes: list[str]) -> None:
        self.rows: dict[int, dict[str, float]] = {}  # wandb step -> scalars
        self.map_classes = map_classes

    def add(self, step: int, metrics: dict) -> None:
        """Record one checkpoint's scalars (merged with anything already known for that step)."""
        scalars = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and np.isfinite(v)}
        self.rows.setdefault(step, {}).update(scalars)

    def seed_from_run(self, run) -> int:
        """Load the scalars an earlier session of this wandb run logged; returns how many steps."""
        import wandb

        api_run = wandb.Api().run(f"{run.entity}/{run.project}/{run.id}")
        n = 0
        for row in api_run.scan_history():
            step = row.get("_step")
            scalars = {k: v for k, v in row.items() if k.startswith(("det/", "map/", "det_class/"))
                       and isinstance(v, (int, float))}
            if step is not None and scalars:
                self.add(int(step), scalars)
                n += 1
        return n

    def chart(self, keys: list[str], names: list[str], title: str):
        """wandb line_series of `keys` over epochs (start = -1); None when no key has a value yet."""
        import wandb

        xs, ys, kept = [], [], []
        for key, name in zip(keys, names):
            steps = [s for s in sorted(self.rows) if key in self.rows[s]]
            if steps:
                xs.append([s - 1 for s in steps])
                ys.append([self.rows[s][key] for s in steps])
                kept.append(name)
        if not kept:
            return None
        return wandb.plot.line_series(xs=xs, ys=ys, keys=kept, title=title, xname="epoch (-1 = start)")

    def charts(self, class_names: list[str]) -> dict:
        """All 'over epochs' charts."""
        m = self.map_classes
        specs = {
            "curves/map_iou_per_class": ([f"map/iou_{c}" for c in m] + ["map/miou"], m + ["mIoU"],
                                         "BEV map IoU per class over epochs"),
            "curves/map_precision_per_class": ([f"map/precision_{c}" for c in m], m,
                                               "BEV map precision per class over epochs"),
            "curves/map_recall_per_class": ([f"map/recall_{c}" for c in m], m, "BEV map recall per class over epochs"),
            "curves/det_ap_by_box_iou": ([f"det/ap_iou_{t:g}" for t in IOU_THRESHOLDS] + ["det/map_iou"],
                                         [f"IoU {t:g}" for t in IOU_THRESHOLDS] + ["mean"],
                                         "Detection AP by BEV box-IoU threshold over epochs"),
            "curves/det_ap_by_distance": ([f"det/ap_dist_{d:g}m" for d in DIST_THRESHOLDS_M] + ["det/map_dist"],
                                          [f"{d:g} m" for d in DIST_THRESHOLDS_M] + ["mean"],
                                          "Detection AP by centre-distance threshold over epochs"),
            "curves/det_box_iou": (["det/iou_matched", "det/iou_best_gt"],
                                   ["mean IoU of matched boxes", "mean best IoU per GT box"],
                                   "Detection box IoU over epochs"),
            "curves/det_errors": (["det/translation_err_m", "det/scale_err", "det/orientation_err_rad"],
                                  ["translation (m)", "scale (1 - IoU)", "orientation (rad)"],
                                  "Detection errors of matched boxes over epochs"),
            "curves/det_precision_recall": (["det/ap", "det/precision", "det/recall", "det/class_acc"],
                                            ["AP (2 m)", "precision", "recall", "class accuracy"],
                                            "Detection AP, precision, recall over epochs"),
            "curves/det_class_ap": ([f"det_class/ap_{c}" for c in class_names], class_names,
                                    "Class-aware detection AP (2 m) over epochs"),
        }
        out = {}
        for key, (keys, names, title) in specs.items():
            chart = self.chart(keys, names, title)
            if chart is not None:
                out[key] = chart
        return out


class ProgressTable:
    """Every drawn frame at every checkpoint, logged as one growing wandb table."""

    COLUMNS = ("frame", "step", "checkpoint", "image")

    def __init__(self, scale: float = 0.5) -> None:
        self.rows: list[tuple[int, int, str, Any]] = []
        self.scale = scale

    @staticmethod
    def label(step: int) -> str:
        """Checkpoint name of a wandb step (0 = the starting checkpoint)."""
        return "start" if step == 0 else f"epoch {step - 1}"

    def add(self, step: int, frames: list[np.ndarray]) -> None:
        """Add one checkpoint's frames (RGB arrays, in frame order)."""
        from PIL import Image

        for frame, rgb in enumerate(frames):
            image = Image.fromarray(rgb)
            size = (max(int(image.width * self.scale), 1), max(int(image.height * self.scale), 1))
            self.rows.append((frame, step, self.label(step), image.resize(size)))

    def seed(self, media_dir: Path) -> int:
        """Load earlier frames from a run's media folder (<frame>_<step>_<hash>.png); returns the last step (-1 if none)."""
        from PIL import Image

        by_step: dict[int, dict[int, np.ndarray]] = {}
        for png in media_dir.glob("*.png"):
            frame, step = (int(x) for x in png.stem.split("_")[:2])
            by_step.setdefault(step, {})[frame] = np.asarray(Image.open(png).convert("RGB"))
        for step in sorted(by_step):
            self.add(step, [by_step[step][f] for f in sorted(by_step[step])])
        return max(by_step, default=-1)

    def table(self):
        """wandb.Table of all rows, sorted by frame then step."""
        import wandb

        rows = sorted(self.rows, key=lambda r: (r[0], r[1]))
        return wandb.Table(columns=list(self.COLUMNS), data=[[f, s, c, wandb.Image(img)] for f, s, c, img in rows])


class TrainingViz:
    """
    Scores the training model on fixed frames and builds the dict to log in the training run.

    Call it with the epoch just finished (-1 = the starting weights, before any training);
    `history` and `progress` grow so the curves and the frame table span the whole run.
    """

    def __init__(self, settings: VizSettings, bundle: Any, tap: Any) -> None:
        self.viewer = Viewer(settings, bundle, tap)
        self.history = History(self.viewer.map_classes)
        self.progress = ProgressTable()

    def __call__(self, epoch: int) -> dict:
        label = "start" if epoch < 0 else f"epoch {epoch}"
        metrics = self.viewer.evaluate(label)
        self.history.add(epoch + 1, metrics)
        self.progress.add(epoch + 1, self.viewer.last_frames)
        log.info("viz %s: %s", label, {k: round(v, 4) for k, v in metrics.items()
                                         if isinstance(v, float) and k in KEY_SCALARS})
        return {"checkpoint_epoch": epoch, **metrics, "frames_progress": self.progress.table(),
                **self.history.charts(self.viewer.class_names)}


KEY_SCALARS = ("det/ap", "det/precision", "det/recall", "det/map_iou", "det/iou_matched", "map/miou")
