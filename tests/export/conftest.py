"""Shared fixture: a synthetic raw scene exported once per test module."""
from __future__ import annotations

from dataclasses import replace

import pytest

from ptw_risk.common.dataset_config import load_bev_map, load_categories, load_splits
from ptw_risk.export.config_schema import load_export_config
from ptw_risk.export.export_dataset import export_dataset
from ptw_risk.export.export_scene import ExportDeps
from tests.export.synthetic_raw import make_raw_scene


@pytest.fixture(scope="session")
def exported(tmp_path_factory):
    """(data_root, tables) of the synthetic scene exported with the repository configs."""
    raw_root = tmp_path_factory.mktemp("raw")
    data_root = tmp_path_factory.mktemp("data")
    make_raw_scene(raw_root)
    cfg = load_export_config()
    # The synthetic faces are 8 x 8 px: lower the MOT visibility threshold accordingly.
    cfg = replace(cfg, mot=replace(cfg.mot, min_visible_px=1))
    deps = ExportDeps(cfg, load_categories(), load_bev_map(), data_root)
    tables = export_dataset(raw_root, deps, load_splits())
    return data_root, tables
