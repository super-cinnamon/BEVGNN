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


def test_export_then_make_formats(exported, tmp_path):  # noqa: F811
    """Format images are found across all six faces and named after the CUBE_F file."""
    from ptw_risk.formats.config_schema import load_cube_source
    from ptw_risk.formats.run import run_make_formats

    data_root, _ = exported
    run_make_formats(data_root / "samples", tmp_path, ["equirect"], ["budget"], load_cube_source())
    n_frames = len(list((data_root / "samples" / "CUBE_F").iterdir()))
    written = sorted((tmp_path / "equirect" / "budget" / "IMG_PANORAMA").glob("*.jpg"))
    assert n_frames > 0 and len(written) == n_frames
    assert "__CUBE_F__" in written[0].name


def test_smoke_configs_load():
    """The README's small end-to-end run uses these configs; they must match the schemas."""
    from ptw_risk.evaluation.config_schema import load_benchmark_config
    from ptw_risk.training.config_schema import load_stage3_config

    stage3 = load_stage3_config("smoke/stage3.yaml")
    bench = load_benchmark_config("smoke/benchmark.yaml")
    assert [e.run_name for e in bench.entries] == [stage3.run_name]
