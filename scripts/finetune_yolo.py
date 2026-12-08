"""
finetune_yolo.py

CLI: build the YOLO dataset (COCO classes + ego_rider + ego_vehicle, all formats) and
fine-tune the tracker's YOLOv12 detector (spec §11).

Usage:
    python scripts/finetune_yolo.py [--build-only]
"""
from __future__ import annotations

import argparse

from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.tracking.yolo_finetune.run_finetune import run_finetune


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-only", action="store_true", help="write the dataset, do not train")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    run_finetune(args.build_only)


if __name__ == "__main__":
    main()
