"""
generate.py

CLI for CARLA data generation (spec §5). Parses arguments, loads configs and calls
`ptw_risk.generation.generate_scene.generate_scenes`. No logic here.

Example:
    python scripts/generate.py --scenario cut_in --split train --n-scenes 5 --first-seed 100
"""
from __future__ import annotations

import argparse

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.generation.config_schema import load_generation_config
from ptw_risk.generation.generate_scene import generate_scenes


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True, help="scenario type (configs/carla/scenarios/<type>.yaml)")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--n-scenes", type=int, required=True)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--carla-config-dir", default="carla", help="folder under configs/")
    parser.add_argument("--paths", default="paths.yaml")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    generate_scenes(args.scenario, args.split, args.n_scenes, args.first_seed,
                    load_generation_config(args.carla_config_dir), load_paths(args.paths))


if __name__ == "__main__":
    main()
