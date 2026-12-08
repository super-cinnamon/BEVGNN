"""Tests for common/config.py."""
from dataclasses import dataclass
from typing import Literal, Optional

import pytest
import yaml

from ptw_risk.common.config import ConfigError, from_dict, load_config, load_paths, to_dict, write_run_config


@dataclass(frozen=True)
class Inner:
    radius_m: float
    names: list[str]


@dataclass(frozen=True)
class Outer:
    rule: Literal["radius", "knn"]
    inner: Inner
    k: int = 2
    note: Optional[str] = None


def test_nested_and_int_to_float(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"rule": "knn", "inner": {"radius_m": 20, "names": ["a"]}}))
    cfg = load_config(path, Outer)
    assert cfg.inner.radius_m == 20.0 and isinstance(cfg.inner.radius_m, float) and cfg.k == 2


def test_errors():
    with pytest.raises(ConfigError, match="unknown keys"):
        from_dict(Inner, {"radius_m": 1.0, "names": [], "typo": 1})
    with pytest.raises(ConfigError, match="missing required key"):
        from_dict(Inner, {"radius_m": 1.0})
    with pytest.raises(ConfigError, match="expected float"):
        from_dict(Inner, {"radius_m": "x", "names": []})
    with pytest.raises(ConfigError, match="not one of"):
        from_dict(Outer, {"rule": "bad", "inner": {"radius_m": 1, "names": []}})


def test_write_run_config(tmp_path):
    cfg = from_dict(Outer, {"rule": "radius", "inner": {"radius_m": 1, "names": ["x"]}})
    out = write_run_config({"outer": cfg}, tmp_path)
    assert yaml.safe_load(out.read_text())["outer"] == to_dict(cfg)


def test_repo_paths_load():
    paths = load_paths()
    assert paths.data_root.is_absolute()
