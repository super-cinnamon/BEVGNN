"""
viz_perception.py

Follow a Stage 1 run and show in wandb how perception learns: for each checkpoint (the
optional starting one, then every epoch's stage1_last.pt as training saves it), run the
model on fixed test-split keyframes and log
  - det/*  : class-agnostic detection AP (2 m centre distance), precision / recall at the
             score threshold, class accuracy, predictions and ground truth per frame;
  - det/*  (also): AP at several centre distances and BEV box-IoU thresholds, mean IoU of
             matched boxes, best IoU per ground-truth box, translation / scale / orientation
             errors; det_class/ap_<class>: class-aware AP;
  - map/*  : per-class IoU, precision, recall and ground-truth share; mIoU; pixel accuracy;
  - plots/ : detection precision-recall curves (by distance and by IoU), map confusion
             matrix, per-class IoU bars, at the current checkpoint;
  - curves/: every IoU / AP family over epochs as one multi-line chart each (start included);
  - frames/: one figure per image frame (360 view with centres, map GT vs prediction,
             top-down boxes); the wandb step slider walks through epochs;
  - frames_progress: a table of every drawn frame at every checkpoint so far (one row per
             frame and checkpoint), to compare epochs side by side.
wandb step = checkpoint epoch + 1 (0 = the --init checkpoint). Runs beside training on
another GPU; reads each checkpoint once its file has stopped changing.

Usage:
    python scripts/viz_perception.py --format equirect --run-dir runs/perception/stage1_long/equirect \
        --init runs/perception/stage1/equirect/stage1_last.pt --last-epoch 9
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ptw_risk.common.experiment_log import load_wandb_config, start_wandb
from ptw_risk.common.logging_utils import get_logger, setup_logging
from ptw_risk.perception.viz_logger import History, ProgressTable, Viewer
from ptw_risk.training.checkpoints import load_checkpoint

log = get_logger("viz_perception")


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Stage 1 run directory to follow")
    parser.add_argument("--init", type=Path, help="checkpoint the run started from (logged at step 0)")
    parser.add_argument("--last-epoch", type=int, help="stop after this epoch (default: one pass, no waiting)")
    parser.add_argument("--config", default="perception/stage1.yaml", help="Stage 1 config (keyframe period)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--frames", type=int, default=60, help="keyframes scored per checkpoint")
    parser.add_argument("--images", type=int, default=6, help="of those, frames drawn")
    parser.add_argument("--range-m", type=float, default=51.2, help="detection range (square)")
    parser.add_argument("--match-m", type=float, default=2.0, help="centre distance for a match")
    parser.add_argument("--score-thresh", type=float, default=0.3)
    parser.add_argument("--poll-s", type=float, default=60.0)
    parser.add_argument("--run-name", help="wandb run name (default: stage1_<format>_<config stem>_viz)")
    parser.add_argument("--wandb", default="logging/wandb.yaml", help="wandb config")
    parser.add_argument("--resume-id", help="continue this wandb run (e.g. after a restart)")
    parser.add_argument("--seed-media", type=Path,
                        help="media/images/frames folder of the resumed run: earlier frame images for the table")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def stable_checkpoint(path: Path, last_mtime: float | None, poll_s: float) -> bool:
    """True when `path` exists, is new since `last_mtime`, and has not changed for one poll interval."""
    if not path.exists():
        return False
    before = path.stat()
    if last_mtime is not None and before.st_mtime == last_mtime:
        return False
    time.sleep(min(poll_s, 30.0))
    after = path.stat() if path.exists() else None
    return after is not None and after.st_mtime == before.st_mtime and after.st_size == before.st_size


def main() -> None:
    """Follow the run and log each checkpoint."""
    args = parse_args()
    setup_logging(args.log_level)
    viewer = Viewer(args)
    run_name = args.run_name or f"stage1_{args.format}_{Path(args.config).stem}_viz"
    sink = start_wandb(load_wandb_config(args.wandb), run_name, {"viz": vars(args)}, args.run_dir / "viz",
                       resume_id=args.resume_id)
    if sink is None:
        raise SystemExit("wandb is disabled in the wandb config; nothing to log to")
    progress = ProgressTable()
    history = History(viewer.map_classes)
    if args.resume_id:
        log.info("history seeded with %d earlier logged checkpoints", history.seed_from_run(sink.run))
    last_epoch = -1
    if args.seed_media is not None:
        last_epoch = progress.seed(args.seed_media) - 1  # wandb step = epoch + 1
        log.info("table seeded with %d earlier frame images (up to epoch %d)", len(progress.rows), last_epoch)
    try:
        if args.init is not None:
            info = load_checkpoint(args.init, viewer.bundle.model)
            metrics = viewer.evaluate(f"start ({args.init.name}, epoch {info['epoch']})")
            history.add(0, metrics)
            if args.resume_id:  # step 0 is already in the run: only fill the start point of the curves
                log.info("start re-scored for the curves: %s",
                         {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
            else:
                progress.add(0, viewer.last_frames)
                sink.log({"checkpoint_epoch": -1, **metrics, "frames_progress": progress.table(),
                          **history.charts(viewer.class_names)}, step=0)
                sink.flush(step=0)
                log.info("start: %s", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
        path, last_mtime = args.run_dir / "stage1_last.pt", None
        while True:
            if stable_checkpoint(path, last_mtime, args.poll_s):
                mtime = path.stat().st_mtime
                try:
                    info = load_checkpoint(path, viewer.bundle.model)
                except Exception as err:  # partially written: retry at the next poll
                    log.warning("could not read %s yet (%s); retrying", path, err)
                    continue
                last_mtime = mtime
                if info["epoch"] > last_epoch:
                    last_epoch = info["epoch"]
                    metrics = viewer.evaluate(f"epoch {last_epoch}")
                    progress.add(last_epoch + 1, viewer.last_frames)
                    history.add(last_epoch + 1, metrics)
                    sink.log({"checkpoint_epoch": last_epoch, **metrics, "frames_progress": progress.table(),
                              **history.charts(viewer.class_names)}, step=last_epoch + 1)
                    sink.flush(step=last_epoch + 1)
                    log.info("epoch %d: %s", last_epoch,
                             {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
            if args.last_epoch is None or last_epoch >= args.last_epoch:
                break
            time.sleep(args.poll_s)
    finally:
        sink.finish()


if __name__ == "__main__":
    main()
