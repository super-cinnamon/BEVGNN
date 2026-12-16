"""
export.py

CLI: export raw generator scenes into the dataset (spec §6). Thin entry point: parses
arguments, loads configs and calls export.export_dataset.export_dataset.

Usage:
    python scripts/export.py [--scenes s0001 s0002] [--config dataset/export.yaml] [--splits dataset/splits.yaml]
"""
from __future__ import annotations

import argparse

from ptw_risk.common.config import load_paths, write_run_config
from ptw_risk.common.dataset_config import load_bev_map, load_categories, load_splits
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.export.config_schema import load_export_config
from ptw_risk.export.export_dataset import export_dataset
from ptw_risk.export.export_scene import ExportDeps


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="dataset/export.yaml", help="export config (relative to configs/)")
    parser.add_argument("--paths", default="paths.yaml", help="paths config (relative to configs/)")
    parser.add_argument("--splits", default="dataset/splits.yaml", help="splits config (relative to configs/)")
    parser.add_argument("--scenes", nargs="*", default=None, help="only these raw scene names")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    paths = load_paths(args.paths)
    deps = ExportDeps(load_export_config(args.config), load_categories(), load_bev_map(), paths.data_root)
    splits = load_splits(args.splits)
    write_run_config({"export": deps.cfg, "categories": deps.categories, "bev_map": deps.bev_map, "splits": splits},
                     paths.data_root)
    export_dataset(paths.raw_root, deps, splits, args.scenes)


if __name__ == "__main__":
    main()
