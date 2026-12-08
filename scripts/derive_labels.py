"""
derive_labels.py

CLI: derive action and pair labels from the dataset's agent_state table (spec §7).

Usage:
    python scripts/derive_labels.py [--paths paths.yaml] [--config dataset/labels.yaml]
"""
from __future__ import annotations

import argparse

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.labels.config_schema import load_labels_config
from ptw_risk.labels.run import run_derive_labels


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default="paths.yaml", help="paths config (relative to configs/)")
    parser.add_argument("--config", default="dataset/labels.yaml", help="labels config (relative to configs/)")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    run_derive_labels(load_paths(args.paths), load_labels_config(args.config))


if __name__ == "__main__":
    main()
