"""
run.py

File-level driver of label derivation: reads the extension tables of the dataset, derives
labels and writes the `action` and `pair_label` tables (spec §6.3, §7).

Tables are partitioned by scene (common/io/ext_store.py):
<data_root>/ext/<table>/<scene>.parquet. Reads agent_state (required), lane and event
(optional); writes action and pair_label, one scene at a time.

Inputs : PathsConfig, LabelsConfig
Outputs: <data_root>/ext/action/<scene>.parquet, <data_root>/ext/pair_label/<scene>.parquet
Used by: scripts/derive_labels.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.config import PathsConfig, write_run_config
from ptw_risk.common.io.ext_store import (EXT_DIR, ext_table_scenes, read_ext_partition,
                                           write_ext_partition)
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.labels.config_schema import LabelsConfig
from ptw_risk.labels.derive import derive_labels

log = get_logger(__name__)

def derive_scene_labels(data_root: Path, scene_name: str, cfg: LabelsConfig) -> tuple[int, int]:
    """
    Derive and write the action and pair_label partitions of one scene.

    Returns:
        (number of action rows, number of pair rows).
    """
    agent_state = read_ext_partition(data_root, "agent_state", scene_name)
    lane = read_ext_partition(data_root, "lane", scene_name)
    events = read_ext_partition(data_root, "event", scene_name)
    actions, pairs = derive_labels(agent_state, lane, cfg, events)
    write_ext_partition(actions, data_root, "action", scene_name)
    write_ext_partition(pairs, data_root, "pair_label", scene_name)
    return len(actions), len(pairs)


def run_derive_labels(paths: PathsConfig, cfg: LabelsConfig) -> None:
    """
    Derive and write the action and pair_label tables of every scene at paths.data_root.
    """
    scenes = ext_table_scenes(paths.data_root, "agent_state")
    if not scenes:
        raise FileNotFoundError(f"no agent_state partitions under {paths.data_root}")
    for scene_name in scenes:
        n_actions, n_pairs = derive_scene_labels(Path(paths.data_root), scene_name, cfg)
        log.info("%s: %d action rows, %d pair rows", scene_name, n_actions, n_pairs)
    write_run_config({"labels": cfg}, Path(paths.data_root) / EXT_DIR / f"labels_v{cfg.label_version}")
    log.info("derived labels for %d scenes (label version %s)", len(scenes), cfg.label_version)
