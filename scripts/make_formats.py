"""
make_formats.py

CLI: resample the cube frames of the dataset into the benchmark formats (spec §9).

Usage:
    python scripts/make_formats.py [--formats nuscenes6 cube4 wide4 equirect] [--conditions budget native]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.formats.config_schema import FORMAT_NAMES, load_budget, load_cube_source
from ptw_risk.formats.run import run_make_formats


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default="paths.yaml", help="paths config (relative to configs/)")
    parser.add_argument("--samples-dir", type=Path, help="default: <data_root>/samples")
    parser.add_argument("--out-dir", type=Path, help="default: <data_root>/formats")
    parser.add_argument("--formats", nargs="+", default=list(FORMAT_NAMES), choices=FORMAT_NAMES)
    parser.add_argument("--conditions", nargs="+", choices=["budget", "native"],
                        help="default: budget, plus native if budget.yaml: also_run_native")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    paths = load_paths(args.paths)
    conditions = args.conditions or (["budget", "native"] if load_budget().also_run_native else ["budget"])
    run_make_formats(args.samples_dir or paths.data_root / "samples", args.out_dir or paths.data_root / "formats",
                     args.formats, conditions, load_cube_source())


if __name__ == "__main__":
    main()
