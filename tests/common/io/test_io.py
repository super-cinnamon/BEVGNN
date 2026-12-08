"""Tests for common/io round trips."""
import numpy as np
import pandas as pd

from ptw_risk.common.io.json_io import read_json, read_jsonl, write_json, write_jsonl
from ptw_risk.common.io.mask_io import read_instance_png, read_mask, write_instance_png, write_mask
from ptw_risk.common.io.mot_io import read_mot, write_mot
from ptw_risk.common.io.parquet_io import read_table, write_table


def test_json_and_jsonl_gz(tmp_path):
    write_json({"a": 1}, tmp_path / "x.json")
    write_jsonl([{"t": 0}, {"t": 1}], tmp_path / "x.jsonl.gz")
    assert read_json(tmp_path / "x.json") == {"a": 1}
    assert read_jsonl(tmp_path / "x.jsonl.gz") == [{"t": 0}, {"t": 1}]


def test_parquet(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    write_table(df, tmp_path / "t.parquet")
    assert read_table(tmp_path / "t.parquet").equals(df)


def test_masks(tmp_path):
    mask = np.arange(12, dtype=np.uint16).reshape(3, 4) * 1000
    write_mask(mask, tmp_path / "m.png")
    assert np.array_equal(read_mask(tmp_path / "m.png"), mask)
    tag = np.full((2, 2), 4, np.uint8)
    inst = np.array([[1, 300], [65535, 0]])
    write_instance_png(tag, inst, tmp_path / "i.png")
    tag2, inst2 = read_instance_png(tmp_path / "i.png")
    assert np.array_equal(tag2, tag) and np.array_equal(inst2, inst)


def test_mot_round_trip(tmp_path):
    df = pd.DataFrame({"frame": [1, 1], "track_id": [3, 4], "x": [990.0, 5.0], "y": [1.0, 2.0],
                       "w": [30.0, 4.0], "h": [5.0, 6.0]})
    write_mot(df, tmp_path / "s.txt")
    back = read_mot(tmp_path / "s.txt")
    assert list(back.track_id) == [3, 4] and back.x.iloc[0] == 990.0
