"""
tracker_entry.py

Runs INSIDE the isolated tracker environment (envs/tracker.yml, Python 3.8) as a
subprocess started by run_tracker.py. It must not import ptw_risk (not installed there).

The official Object_Tracking.py reads a video and writes no MOT text (its MOT path is
commented out), and loads a hard-coded "yolo12n.pt". This driver reuses the official
library functions on a folder of equirect frames instead:
  - panoramic_detection.improved_OD.load_model / predict_one_frame (4 sub-images, FOV 120,
    reprojection and merging across sub-image borders),
  - the tracker (StrongSORT submodule, or the in-repo DeepSort fallback),
and writes one MOT line per track per frame:
  frame (1-based), id, x, y, w, h, score, yolo_class_index, -1, -1
Boxes keep the tracker's pixel coordinates (they may cross the seam: x + w > W).

Inputs : --repo, --frames, --out, --weights and the detection / tracking options
Outputs: MOT text file
Used by: run_tracker.py (through `conda run`)
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys

log = logging.getLogger("tracker_entry")


def parse_args(argv=None) -> argparse.Namespace:
    """Command-line options (mirrors build_tracker_command in run_tracker.py)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--frame-glob", default="*.jpg")
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tracker-type", choices=["strongsort", "deepsort"], required=True)
    parser.add_argument("--reid-checkpoint", required=True)
    parser.add_argument("--fov", type=int, required=True)
    parser.add_argument("--thetas", type=int, nargs="+", required=True)
    parser.add_argument("--phis", type=int, nargs="+", required=True)
    parser.add_argument("--sub-image-px", type=int, required=True)
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--nms-threshold", type=float, required=True)
    parser.add_argument("--classes", type=int, nargs="+", required=True)
    parser.add_argument("--prevent-different-classes-match", type=int, choices=[0, 1], required=True)
    parser.add_argument("--match-across-boundary", type=int, choices=[0, 1], required=True)
    return parser.parse_args(argv)


def mot_lines(frame_number: int, track_outputs) -> list:
    """
    MOT lines of one frame from the tracker output rows
    [x1, y1, x2, y2, class, score, ..., track_id] (Object_Tracking.py column order).
    """
    lines = []
    for row in track_outputs:
        x1, y1, x2, y2 = (float(v) for v in row[:4])
        cls, score, track_id = int(row[4]), float(row[5]), int(row[-1])
        lines.append("%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,%d,-1,-1" % (frame_number, track_id, x1, y1, x2 - x1, y2 - y1, score, cls))
    return lines


def build_tracker(args: argparse.Namespace):
    """The official tracker object (StrongSORT submodule, else DeepSort)."""
    import torch

    checkpoint = os.path.join(args.repo, args.reid_checkpoint)
    if args.tracker_type == "strongsort":
        from strongsort.strong_sort_new import StrongSort  # VERIFY (spec §22): submodule must be checked out

        return StrongSort(checkpoint, use_cuda=torch.cuda.is_available())
    from deep_sort.deep_sort import DeepSort

    return DeepSort(checkpoint, use_cuda=torch.cuda.is_available())


def load_detector(args: argparse.Namespace, width: int, height: int):
    """Official load_model, then the YOLO predictor swapped for our weights (swap_detector.py)."""
    from panoramic_detection.improved_OD import load_model
    from ultralytics import YOLO

    _, _, yolo_cfg = load_model("YOLO", args.sub_image_px, 10000, width / height,
                                args.score_threshold, args.nms_threshold)
    return YOLO(args.weights), yolo_cfg


def run(args: argparse.Namespace) -> None:
    """Detect and track every frame, then write the MOT file."""
    import cv2
    import numpy as np
    from panoramic_detection import improved_OD as OD

    frames = sorted(glob.glob(os.path.join(args.frames, args.frame_glob)))
    if not frames:
        raise FileNotFoundError("no frames matching %s in %s" % (args.frame_glob, args.frames))
    first = cv2.imread(frames[0])
    height, width = first.shape[:2]
    predictor, yolo_cfg = load_detector(args, width, height)
    tracker = build_tracker(args)
    lines = []
    for number, path in enumerate(frames, start=1):
        image = cv2.imread(path)
        # is_project_class=False keeps YOLO class indices (no remapping to the authors' 7 labels).
        boxes, classes, scores = OD.predict_one_frame(args.fov, args.thetas, args.phis, image, predictor, width, height,
                                                      args.classes, False, True, "YOLO",
                                                      not bool(args.match_across_boundary), yolo_cfg)
        outputs = tracker.update(np.array(OD.xyxy2xcycwh(boxes)), np.array(classes), np.array(scores), image,
                                 bool(args.prevent_different_classes_match), bool(args.match_across_boundary))
        lines += mot_lines(number, outputs)
    with open(args.out, "w") as handle:
        handle.write("\n".join(lines) + ("\n" if lines else ""))
    log.info("wrote %d MOT rows for %d frames to %s", len(lines), len(frames), args.out)


def main(argv=None) -> None:
    """Entry point: the tracker repository must be importable (it is the working directory)."""
    logging.basicConfig(level="INFO")
    args = parse_args(argv)
    sys.path.insert(0, args.repo)
    sys.path.insert(0, os.path.join(args.repo, "detectron2"))
    run(args)


if __name__ == "__main__":
    main()
