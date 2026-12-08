"""
run.py

File-level driver of label derivation: reads the extension tables of the dataset, derives
labels and writes the `action` and `pair_label` tables (spec §6.3, §7).

Table files: <data_root>/ext/<table>.parquet (agent_state, lane, event in; action,
pair_label out). lane and event are optional.

Inputs : PathsConfig, LabelsConfig
Outputs: <data_root>/ext/action.parquet, <data_root>/ext/pair_label.parquet
Used by: scripts/derive_labels.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.io.parquet_io import read_table, write_table
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.labels.config_schema import LabelsConfig
from ptw_risk.labels.derive import derive_labels

log = get_logger(__name__)

EXT_DIR = "ext"


def ext_table_path(data_root: Path, table: str) -> Path:
    """Path of an extension table: <data_root>/ext/<table>.parquet."""
    return Path(data_root) / EXT_DIR / f"{table}.parquet"


def read_optional_table(data_root: Path, table: str) -> pd.DataFrame | None:
    """Read an extension table if it exists, else None (logged)."""
    path = ext_table_path(data_root, table)
    if not path.exists():
        log.warning("optional table %s not found; continuing without it", path)
        return None
    return read_table(path)


def run_derive_labels(paths: PathsConfig, cfg: LabelsConfig) -> None:
    """
    Derive and write the action and pair_label tables of the dataset at paths.data_root.
    """
    agent_state = read_table(ext_table_path(paths.data_root, "agent_state"))
    lane = read_optional_table(paths.data_root, "lane")
    events = read_optional_table(paths.data_root, "event")
    actions, pairs = derive_labels(agent_state, lane, cfg, events)
    write_table(actions, ext_table_path(paths.data_root, "action"))
    write_table(pairs, ext_table_path(paths.data_root, "pair_label"))
    write_run_config({"labels": cfg}, Path(paths.data_root) / EXT_DIR / f"labels_v{cfg.label_version}")
    log.info("wrote %d action rows and %d pair rows (label version %s)", len(actions), len(pairs), cfg.label_version)
