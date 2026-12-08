"""
Cross-task check: a synthetic raw scene goes through export (§6) and label derivation (§7)
using the shared per-scene extension-table layout (common/io/ext_store.py).
"""
from dataclasses import replace

from ptw_risk.common.config import load_paths
from ptw_risk.common.io.ext_store import ext_table_scenes, read_ext_table
from ptw_risk.common.schemas import ACTION_COLUMNS, PAIR_LABEL_COLUMNS
from ptw_risk.labels.config_schema import load_labels_config
from ptw_risk.labels.run import run_derive_labels
from tests.export.conftest import exported  # noqa: F401  (re-export pytest fixture)


def test_export_then_derive_labels(exported):  # noqa: F811
    data_root, _ = exported
    cfg = replace(load_labels_config(), keep_incomplete_future=True)
    run_derive_labels(replace(load_paths(), data_root=data_root), cfg)
    scenes = ext_table_scenes(data_root, "agent_state")
    assert scenes and ext_table_scenes(data_root, "action") == scenes
    actions = read_ext_table(data_root, "action")
    pairs = read_ext_table(data_root, "pair_label")
    assert list(actions.columns) == ACTION_COLUMNS and len(actions) > 0
    assert set(PAIR_LABEL_COLUMNS) <= set(pairs.columns) and len(pairs) > 0
