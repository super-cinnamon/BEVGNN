"""
config.py

Loads YAML files into frozen dataclasses, checks required keys and types, and fails with
a clear message (spec §3.1). This is the only module that reads configuration YAML.

Each task declares its own config dataclasses (in `<task>/config_schema.py`) and loads them
with `load_config(path, MyConfig)`. Nested dataclasses, lists, tuples, dicts, Optional and
Literal fields are supported. No Hydra, no magic: plain YAML + dataclasses.

Inputs : YAML file paths, dataclass types
Outputs: frozen dataclass instances; `run_config.yaml` files next to run outputs
Used by: every task and script
"""
from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)

T = TypeVar("T")

# The repository root is three levels above this file: src/ptw_risk/common/config.py.
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPO_ROOT / "configs"


class ConfigError(ValueError):
    """Raised when a YAML file does not match its dataclass."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """
    Read a YAML file into a plain dict.

    Args:
        path: absolute path, or path relative to `configs/`.

    Returns:
        Parsed mapping (empty dict for an empty file).
    """
    resolved = resolve_config_path(path)
    with open(resolved, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{resolved}: top level must be a mapping, got {type(data).__name__}")
    return data


def resolve_config_path(path: str | Path) -> Path:
    """
    Resolve a config path: absolute paths are kept, relative ones are looked up in `configs/`.

    Args:
        path: e.g. "graph/builder.yaml".

    Returns:
        Absolute path to an existing file.
    """
    candidate = Path(path)
    if not candidate.is_absolute() and not candidate.exists():
        candidate = CONFIG_ROOT / candidate
    if not candidate.exists():
        raise ConfigError(f"config file not found: {path}")
    return candidate


def load_config(path: str | Path, cls: type[T]) -> T:
    """
    Load a YAML file into the dataclass `cls`, validating keys and types.

    Args:
        path: YAML path (absolute, or relative to `configs/`).
        cls:  dataclass type describing the file.

    Returns:
        Instance of `cls`.

    Example:
        >>> cfg = load_config("graph/builder.yaml", BuilderConfig)
    """
    return from_dict(cls, load_yaml(path), where=str(path))


def from_dict(cls: type[T], data: dict[str, Any], where: str = "<dict>") -> T:
    """
    Build the dataclass `cls` from a mapping, recursively.

    Missing keys that have a dataclass default are allowed (the default should mirror the
    YAML; prefer putting defaults in YAML). Unknown keys are an error, so typos are caught.

    Args:
        cls:   dataclass type.
        data:  mapping, usually parsed YAML.
        where: human-readable location for error messages.

    Returns:
        Instance of `cls`.
    """
    if not dataclasses.is_dataclass(cls):
        raise ConfigError(f"{where}: {cls} is not a dataclass")
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping for {cls.__name__}, got {type(data).__name__}")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    check_unknown_keys(data, fields, where)
    values = {}
    for name, field in fields.items():
        if name in data:
            values[name] = coerce(hints[name], data[name], f"{where}.{name}")
        elif not has_default(field):
            raise ConfigError(f"{where}: missing required key '{name}'")
    return cls(**values)


def check_unknown_keys(data: dict[str, Any], fields: dict[str, Any], where: str) -> None:
    """Fail on keys that the dataclass does not declare (usually typos)."""
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {sorted(fields)}")


def has_default(field: dataclasses.Field) -> bool:
    """True if the dataclass field has a default value or default factory."""
    return field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING


def coerce(hint: Any, value: Any, where: str) -> Any:
    """
    Check `value` against the type hint `hint` and convert containers / nested dataclasses.

    Args:
        hint:  type annotation (e.g. float, list[int], Optional[str], NestedConfig).
        value: raw YAML value.
        where: location for error messages.

    Returns:
        Converted value (lists of lists stay lists; tuple hints give tuples).
    """
    origin = get_origin(hint)
    if hint is Any:
        return value
    if origin in (Union, types.UnionType):
        return coerce_union(hint, value, where)
    if origin is typing.Literal:
        return coerce_literal(hint, value, where)
    if dataclasses.is_dataclass(hint):
        return from_dict(hint, value, where)
    if origin in (list, tuple, dict):
        return coerce_container(hint, value, where)
    return coerce_scalar(hint, value, where)


def coerce_union(hint: Any, value: Any, where: str) -> Any:
    """Try each member of a Union (Optional[X] is Union[X, None]) in order."""
    errors = []
    for member in get_args(hint):
        if member is type(None):
            if value is None:
                return None
            continue
        try:
            return coerce(member, value, where)
        except ConfigError as err:
            errors.append(str(err))
    raise ConfigError(f"{where}: value {value!r} matches no type in {hint}: {errors}")


def coerce_literal(hint: Any, value: Any, where: str) -> Any:
    """Accept only one of the listed literal values."""
    allowed = get_args(hint)
    if value not in allowed:
        raise ConfigError(f"{where}: {value!r} is not one of {list(allowed)}")
    return value


def coerce_container(hint: Any, value: Any, where: str) -> Any:
    """Convert list[...], tuple[...] and dict[...] values element by element."""
    origin, args = get_origin(hint), get_args(hint)
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        key_t, val_t = args if args else (Any, Any)
        return {coerce(key_t, k, f"{where}[{k}]"): coerce(val_t, v, f"{where}[{k}]") for k, v in value.items()}
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
    if origin is tuple:
        return coerce_tuple(args, value, where)
    item_t = args[0] if args else Any
    return [coerce(item_t, item, f"{where}[{i}]") for i, item in enumerate(value)]


def coerce_tuple(args: tuple, value: list, where: str) -> tuple:
    """tuple[X, ...] is homogeneous; tuple[X, Y] has a fixed length."""
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(coerce(args[0], item, f"{where}[{i}]") for i, item in enumerate(value))
    if args and len(args) != len(value):
        raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
    return tuple(coerce(t, item, f"{where}[{i}]") for i, (t, item) in enumerate(zip(args, value)))


def coerce_scalar(hint: Any, value: Any, where: str) -> Any:
    """Check int / float / str / bool; YAML ints are accepted where a float is expected."""
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if hint is int and isinstance(value, bool):
        raise ConfigError(f"{where}: expected int, got bool")
    if hint is Path and isinstance(value, str):
        return Path(value)
    if isinstance(hint, type) and not isinstance(value, hint):
        raise ConfigError(f"{where}: expected {hint.__name__}, got {type(value).__name__} ({value!r})")
    return value


def to_dict(cfg: Any) -> Any:
    """
    Convert a (nested) config dataclass back into plain Python types for YAML dumping.

    Args:
        cfg: dataclass instance, or any value contained in one.

    Returns:
        Plain dict / list / scalar structure.
    """
    if dataclasses.is_dataclass(cfg):
        return {f.name: to_dict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(item) for item in cfg]
    if isinstance(cfg, dict):
        return {k: to_dict(v) for k, v in cfg.items()}
    if isinstance(cfg, Path):
        return str(cfg)
    return cfg


def write_run_config(configs: dict[str, Any], out_dir: str | Path) -> Path:
    """
    Write every resolved config used by a run into `<out_dir>/run_config.yaml` (spec §3.1).

    Args:
        configs: name -> config dataclass (or plain value).
        out_dir: run output directory (created if needed).

    Returns:
        Path of the written file.
    """
    out_path = Path(out_dir) / "run_config.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump({k: to_dict(v) for k, v in configs.items()}, handle, sort_keys=False)
    log.info("wrote resolved config to %s", out_path)
    return out_path


@dataclasses.dataclass(frozen=True)
class PathsConfig:
    """Every filesystem path of the project (configs/paths.yaml). No paths anywhere else."""

    data_root: Path
    cache_root: Path
    graph_root: Path
    runs_root: Path
    weights_root: Path
    raw_root: Path
    real_root: Path
    qwen_drive_repo: Path
    qwen_drive_checkpoint: Path
    tracker_repo: Path
    tracker_env: str
    yolo_weights: Path
    nuscenes_root: Path


def load_paths(path: str | Path = "paths.yaml") -> PathsConfig:
    """
    Load `configs/paths.yaml`; relative paths are made relative to the repository root.

    Args:
        path: YAML path (default: configs/paths.yaml).

    Returns:
        PathsConfig with absolute paths.
    """
    raw = from_dict(PathsConfig, load_yaml(path), where=str(path))
    resolved = {}
    for field in dataclasses.fields(PathsConfig):
        value = getattr(raw, field.name)
        if isinstance(value, Path) and not value.is_absolute():
            value = REPO_ROOT / value
        resolved[field.name] = value
    return PathsConfig(**resolved)
