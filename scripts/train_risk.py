"""
train_risk.py

CLI for Stage 3 (spec §16): train the GNN risk model on cached graphs.
Stage 4 needs a perception adapter and is started from perception code
(training/stage4_joint.run_stage4), not from this script.

Usage:
    python scripts/train_risk.py --config training/stage3.yaml
"""
from __future__ import annotations

import argparse

from ptw_risk.common.config import load_paths
from ptw_risk.common.experiment_log import load_wandb_config
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.model.config_schema import load_gnn_config, load_heads_config
from ptw_risk.training.config_schema import load_stage3_config
from ptw_risk.training.stage3_train import run_stage3


def parse_args() -> argparse.Namespace:
    """Command-line arguments (config paths are relative to configs/ unless absolute)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="training/stage3.yaml")
    parser.add_argument("--gnn", default="model/gnn.yaml")
    parser.add_argument("--heads", default="model/heads.yaml")
    parser.add_argument("--paths", default="paths.yaml")
    parser.add_argument("--wandb", default="logging/wandb.yaml", help="wandb config; 'none' disables tracking")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Load configs and run Stage 3."""
    args = parse_args()
    setup_logging(args.log_level)
    wandb_cfg = None if args.wandb == "none" else load_wandb_config(args.wandb)
    run_stage3(load_stage3_config(args.config), load_paths(args.paths),
               load_gnn_config(args.gnn), load_heads_config(args.heads), wandb_cfg)


if __name__ == "__main__":
    main()
