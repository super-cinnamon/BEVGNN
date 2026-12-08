"""
build_cache.py

Stage 2 entry point (spec §14): caches perception, tracking, matching and graphs for the
given scenes and perception format, then reports graph recall of risky pairs.

Usage:
    python scripts/build_cache.py --format cube4 --scenes scene_0001 scene_0002
"""
from __future__ import annotations

import argparse

from ptw_risk.caching.adapters import default_runners
from ptw_risk.caching.config_schema import load_caching_config
from ptw_risk.caching.run_graph_cache import GraphBuildConfig
from ptw_risk.caching.stage2 import Stage2Configs, load_dataset_tables, run_scene
from ptw_risk.common.config import load_paths, write_run_config
from ptw_risk.common.dataset_config import load_action_names, load_bev_map
from ptw_risk.common.geometry.bev_grid import grid_from_ranges
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.matching.config_schema import load_matching_config


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True, help="perception format (configs/caching.yaml: formats)")
    parser.add_argument("--scenes", nargs="+", required=True, help="scene names")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def load_configs() -> Stage2Configs:
    """Load every config Stage 2 needs."""
    bev = load_bev_map()
    graph = GraphBuildConfig(load_builder_config(), load_features_config(),
                             grid_from_ranges(bev.x_range_m, bev.y_range_m, bev.resolution_m))
    return Stage2Configs(load_caching_config(), load_matching_config(), graph, len(load_action_names()))


def main() -> None:
    """Run Stage 2 for each scene."""
    args = parse_args()
    setup_logging(args.log_level)
    paths, cfgs = load_paths(), load_configs()
    write_run_config({"stage2": cfgs, "paths": paths}, paths.graph_root / args.format / cfgs.caching.model_version)
    tables, runners = load_dataset_tables(paths), default_runners()
    for scene in args.scenes:
        run_scene(scene, args.format, runners, tables, (cfgs, paths))


if __name__ == "__main__":
    main()
