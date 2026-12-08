"""
ingest_real.py

CLI for 2RLS GoPro ingestion (spec §18). Parses arguments, loads configs and calls
`ptw_risk.real_data.ingest.ingest_recording`. No logic here.

Example:
    python scripts/ingest_real.py --video GS010042.mp4 --scene-name rls_0042 --labels risky.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ptw_risk.common.config import load_paths
from ptw_risk.common.logging_utils import setup_logging
from ptw_risk.real_data.config_schema import load_real_data_config
from ptw_risk.real_data.ingest import IngestRequest, ingest_recording


def parse_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--scene-name", required=True)
    parser.add_argument("--labels", type=Path, default=None, help="CSV: scene_name,t_start_s,t_end_s,event_type")
    parser.add_argument("--ego-masks", type=Path, default=None, help="folder of <frame:06d>.png ego masks")
    parser.add_argument("--config", default="real_data.yaml")
    parser.add_argument("--paths", default="paths.yaml")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    setup_logging(args.log_level)
    request = IngestRequest(args.video, args.scene_name, args.labels, args.ego_masks)
    ingest_recording(request, load_real_data_config(args.config), load_paths(args.paths))


if __name__ == "__main__":
    main()
