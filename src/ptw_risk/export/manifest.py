"""
manifest.py

Dataset manifest (spec §6.1, §5.3): dataset version, CARLA versions, generator commits,
label-script version, and per-scene seeds, so that every exported scene can be traced
back to the code and seed that produced it.

Inputs : scene metadata, export config, labels config version
Outputs: <data_root>/manifest.json
Used by: export_dataset.py, audit/inventory.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ptw_risk.common.config import load_yaml
from ptw_risk.common.io.json_io import write_json
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.file_layout import MANIFEST_FILE

LABELS_CONFIG = "dataset/labels.yaml"


def label_version() -> str:
    """Version of the label scripts (configs/dataset/labels.yaml: label_version)."""
    return str(load_yaml(LABELS_CONFIG).get("label_version", "unknown"))


def build_manifest(metas: list[dict[str, Any]], cfg: ExportConfig) -> dict[str, Any]:
    """Manifest content for a set of exported scenes."""
    return {
        "dataset_version": cfg.dataset_version,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "carla_versions": sorted({str(m.get("carla_version", "unknown")) for m in metas}),
        "generator_commits": sorted({str(m.get("generator_commit", "unknown")) for m in metas}),
        "label_version": label_version(),
        "scenes": {m["scene_name"]: {"seed": m["seed"], "carla_version": m.get("carla_version"),
                                     "generator_commit": m.get("generator_commit")} for m in metas},
    }


def write_manifest(manifest: dict[str, Any], data_root: Path) -> Path:
    """Write manifest.json."""
    path = Path(data_root) / MANIFEST_FILE
    write_json(manifest, path)
    return path
