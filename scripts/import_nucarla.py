"""
import_nucarla.py

CLI: import nucarla raw scenes into <paths.raw_root> (common/raw_format.py), ready for
scripts/export.py. Thin entry point: parses arguments, loads configs and calls
raw_import.run.import_scenes.

Usage:
    python scripts/import_nucarla.py --source <nucarla>/data/v11 --scenes-from <dataset>/splits.json
    python scripts/import_nucarla.py --source <nucarla>/data/v11 --scenes scene_a scene_b
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ptw_risk.common.config import load_paths
from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.raw_import.config_schema import load_raw_import_config
from ptw_risk.raw_import.run import import_scenes


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="nucarla data folder holding scenes/ and maps/")
    parser.add_argument("--scenes", nargs="*", default=None, help="scene names to import")
    parser.add_argument("--scenes-from", default=None, help="splits.json whose scenes (all splits) are imported")
    parser.add_argument("--config", default="raw_import.yaml", help="import config (relative to configs/)")
    parser.add_argument("--paths", default="paths.yaml", help="paths config (relative to configs/)")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def scene_list(args: argparse.Namespace) -> list[str]:
    """Scene names from --scenes, or from every split of --scenes-from."""
    if args.scenes:
        return list(args.scenes)
    if args.scenes_from:
        return sorted(name for names in read_json(args.scenes_from).values() for name in names)
    raise SystemExit("give --scenes or --scenes-from")


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    paths = load_paths(args.paths)
    import_scenes(Path(args.source), Path(paths.raw_root), scene_list(args), load_raw_import_config(args.config))


if __name__ == "__main__":
    main()
