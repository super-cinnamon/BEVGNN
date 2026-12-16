"""
audit.py

CLI: audit an exported dataset (spec §8). Thin entry point: parses arguments, loads
configs, builds the audit context and calls audit.runner.run_audit. Writes table.md,
results.json and evidence images to <runs_root>/audit (or --out).

Usage:
    python scripts/audit.py [--out runs/audit]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ptw_risk.audit.config_schema import load_audit_config
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.runner import run_audit
from ptw_risk.common.config import load_paths
from ptw_risk.common.dataset_config import load_bev_map, load_categories, load_splits
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.export.config_schema import load_export_config

REPORT_SUBDIR = "audit"


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="dataset/audit.yaml", help="audit config (relative to configs/)")
    parser.add_argument("--paths", default="paths.yaml", help="paths config (relative to configs/)")
    parser.add_argument("--splits", default="dataset/splits.yaml", help="splits config (relative to configs/)")
    parser.add_argument("--out", default=None, help="report folder (default: <runs_root>/audit)")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    paths = load_paths(args.paths)
    out_dir = Path(args.out) if args.out else paths.runs_root / REPORT_SUBDIR
    ctx = AuditContext(paths.data_root, out_dir / "evidence", load_audit_config(args.config), load_export_config(),
                       load_categories(), load_bev_map(), load_splits(args.splits))
    run_audit(ctx, out_dir)


if __name__ == "__main__":
    main()
