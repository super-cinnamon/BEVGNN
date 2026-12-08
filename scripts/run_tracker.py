"""
run_tracker.py

CLI: run the 360 tracker on one scene's equirect frames in its isolated conda environment
(spec §11). The MOT file is written under <cache_root>/<tracker.yaml frames.raw_output_subdir>.

Usage:
    python scripts/run_tracker.py --scene <scene_name>
"""
from __future__ import annotations

import argparse

from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.tracking.run_tracker import track_scene


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="exported scene name")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    track_scene(args.scene)


if __name__ == "__main__":
    main()
