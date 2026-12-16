"""
build_cache.py

Stage 2 entry point (spec §14): caches perception, tracking, matching and graphs for the
given scenes and perception format, then reports graph recall of risky pairs.

With --oracle, graphs are built from ground-truth agents instead of detections (no
perception or tracking; caching/oracle_inputs.py) and written under model version
"oracle_gt": <graph_root>/<format>/oracle_gt/<rule>/<scene>.pt.

Usage:
    python scripts/build_cache.py --format cube4 --scenes scene_0001 scene_0002
    python scripts/build_cache.py --format equirect --oracle --scenes scene_0001
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from ptw_risk.caching.adapters import default_runners
from ptw_risk.caching.config_schema import load_caching_config
from ptw_risk.caching.run_graph_cache import GraphBuildConfig
from ptw_risk.caching.oracle_inputs import ORACLE_MODEL_VERSION
from ptw_risk.caching.stage2 import OracleSettings, Stage2Configs, run_scenes
from ptw_risk.common.config import load_paths, write_run_config
from ptw_risk.common.dataset_config import load_action_names, load_bev_map, load_categories
from ptw_risk.common.geometry.bev_grid import grid_from_ranges
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.matching.config_schema import load_matching_config
from ptw_risk.perception.config_schema import load_qwen_drive_config


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True, help="perception format (configs/caching.yaml: formats)")
    parser.add_argument("--scenes", nargs="+", required=True, help="scene names")
    parser.add_argument("--oracle", action="store_true", help="build graphs from ground-truth agents")
    parser.add_argument("--oracle-range-m", type=float, default=51.2,
                        help="oracle: keep agents with |x|, |y| <= this (Qwen-Drive detection range)")
    parser.add_argument("--model-version", help="override caching.yaml model_version (cache / graph sub-folder)")
    parser.add_argument("--edge-rules", nargs="+", help="override caching.yaml edge_rules")
    parser.add_argument("--builder", default="graph/builder.yaml", help="graph builder config (edges, filters)")
    parser.add_argument("--features", default="graph/features.yaml", help="graph features config")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def load_configs(oracle_range_m: float | None = None, builder: str = "graph/builder.yaml",
                 features: str = "graph/features.yaml") -> Stage2Configs:
    """Load every config Stage 2 needs (oracle mode when `oracle_range_m` is given)."""
    bev = load_bev_map()
    graph = GraphBuildConfig(load_builder_config(builder), load_features_config(features),
                             grid_from_ranges(bev.x_range_m, bev.y_range_m, bev.resolution_m))
    cfgs = Stage2Configs(load_caching_config(), load_matching_config(), graph, len(load_action_names()))
    if oracle_range_m is None:
        return cfgs
    oracle = OracleSettings(load_categories().names(), load_qwen_drive_config().data.map_subdir,
                            len(bev.classes), oracle_range_m)
    return replace(cfgs, caching=replace(cfgs.caching, model_version=ORACLE_MODEL_VERSION), oracle=oracle)


def main() -> None:
    """Run Stage 2 for the requested scenes."""
    args = parse_args()
    setup_logging(args.log_level)
    paths, cfgs = load_paths(), load_configs(args.oracle_range_m if args.oracle else None,
                                               args.builder, args.features)
    if args.model_version:
        cfgs = replace(cfgs, caching=replace(cfgs.caching, model_version=args.model_version))
    if args.edge_rules:
        cfgs = replace(cfgs, caching=replace(cfgs.caching, edge_rules=list(args.edge_rules)))
    write_run_config({"stage2": cfgs, "paths": paths}, paths.graph_root / args.format / cfgs.caching.model_version)
    run_scenes(args.scenes, args.format, default_runners(), (cfgs, paths))


if __name__ == "__main__":
    main()
