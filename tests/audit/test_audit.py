"""Audit on the synthetic export: clean data passes, injected faults are caught."""
import json
import shutil

import pytest

from ptw_risk.audit.check_result import BLOCKER, FAIL, PASS, SKIP
from ptw_risk.audit.config_schema import load_audit_config
from ptw_risk.audit.context import AuditContext
from ptw_risk.audit.runner import run_audit
from ptw_risk.common.dataset_config import load_bev_map, load_categories, load_splits
from ptw_risk.export.config_schema import load_export_config


def make_ctx(data_root, tmp_path):
    return AuditContext(data_root, tmp_path / "evidence", load_audit_config(), load_export_config(),
                        load_categories(), load_bev_map(), load_splits())


def results_by_name(results):
    return {(r.group, r.name): r for r in results}


@pytest.fixture
def copy_of_export(exported, tmp_path):
    data_root = tmp_path / "data"
    shutil.copytree(exported[0], data_root)
    return data_root


def test_clean_export(exported, tmp_path):
    results = run_audit(make_ctx(exported[0], tmp_path), tmp_path / "report")
    statuses = {r.status for r in results}
    assert BLOCKER not in statuses and FAIL not in statuses, [r for r in results if r.status in (BLOCKER, FAIL)]
    by_name = results_by_name(results)
    assert by_name[("cube", "channel_directions")].status == PASS
    assert by_name[("motion", "pedestrian_velocity")].status == PASS
    assert by_name[("labels", "pair_labels")].status == SKIP  # labels not derived yet
    assert by_name[("ego", "ego_mask_coverage")].evidence
    report = json.loads((tmp_path / "report/results.json").read_text())
    assert report["summary"]["blocker"] == 0 and (tmp_path / "report/table.md").exists()


def test_zero_pedestrian_velocity_is_caught(copy_of_export, tmp_path):
    import pandas as pd
    path = copy_of_export / "ext/agent_state/scene_0001.parquet"
    df = pd.read_parquet(path)
    df.loc[df.category == "pedestrian", ["vx_mps", "vy_mps"]] = 0.0
    df.to_parquet(path, index=False)
    by_name = results_by_name(run_audit(make_ctx(copy_of_export, tmp_path), tmp_path / "r"))
    assert by_name[("motion", "pedestrian_velocity")].status == FAIL


def test_swapped_channel_and_ego_annotation_are_blockers(copy_of_export, tmp_path):
    calib_path = copy_of_export / "v2.0/calibrated_sensor.json"
    calibs = json.loads(calib_path.read_text())
    sensors = {s["token"]: s["channel"] for s in json.loads((copy_of_export / "v2.0/sensor.json").read_text())}
    left = next(c for c in calibs if sensors[c["sensor_token"]] == "CUBE_L")
    right = next(c for c in calibs if sensors[c["sensor_token"]] == "CUBE_R")
    left["rotation"], right["rotation"] = right["rotation"], left["rotation"]
    calib_path.write_text(json.dumps(calibs))
    ann_path = copy_of_export / "v2.0/sample_annotation.json"
    anns = json.loads(ann_path.read_text())
    ego = next(i for i in json.loads((copy_of_export / "v2.0/instance.json").read_text()) if i["is_ego"])
    anns[0]["instance_token"] = ego["token"]
    ann_path.write_text(json.dumps(anns))
    by_name = results_by_name(run_audit(make_ctx(copy_of_export, tmp_path), tmp_path / "r"))
    assert by_name[("cube", "channel_directions")].status == BLOCKER
    assert by_name[("identity", "ego_not_annotated")].status == BLOCKER


def test_missing_inputs_skip_not_crash(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    results = run_audit(make_ctx(empty, tmp_path), tmp_path / "r")
    assert all(r.name != "group_crashed" for r in results), [r for r in results if r.name == "group_crashed"]
    assert results_by_name(results)[("inventory", "json_tables")].status == BLOCKER
