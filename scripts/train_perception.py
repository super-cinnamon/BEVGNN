"""
train_perception.py

CLI: Stage 1 (or optional Stage 1b) perception training for one format (spec §10, §16).

Usage:
    python scripts/train_perception.py --format nuscenes6 [--stage 1|1b] [--run-dir runs/perception/nuscenes6]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.perception.run_stage1 import run_perception_training

FORMATS = ["nuscenes6", "cube4", "wide4", "equirect"]


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True, choices=FORMATS)
    parser.add_argument("--stage", default="1", choices=["1", "1b"])
    parser.add_argument("--run-dir", type=Path, help="default: <runs_root>/perception/stage<stage>/<format>")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    run_dir = args.run_dir or load_paths().runs_root / "perception" / f"stage{args.stage}" / args.format
    run_perception_training(args.stage, args.format, run_dir)


if __name__ == "__main__":
    main()
