"""
context.py

Everything a check needs: dataset root, configs, and cached readers of the JSON tables,
extension tables and per-scene lookups. Missing tables read as None so that checks can
report "skip" instead of crashing.

Inputs : data root, configs
Outputs: AuditContext
Used by: every check group, runner.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ptw_risk.audit.config_schema import AuditConfig
from ptw_risk.common.dataset_config import BevMapConfig, CategoriesConfig, SplitsConfig
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.ext_tables.ext_io import read_ext_table
from ptw_risk.export.nuscenes_tables.table_io import read_nuscenes_table


@dataclass
class AuditContext:
    """Dataset root, configs and table caches."""

    data_root: Path
    evidence_dir: Path
    audit: AuditConfig
    export: ExportConfig
    categories: CategoriesConfig
    bev_map: BevMapConfig
    splits: SplitsConfig
    _tables: dict[str, Any] = field(default_factory=dict)
    _ext: dict[str, Any] = field(default_factory=dict)

    def table(self, name: str) -> list[dict] | None:
        """nuScenes JSON table (cached), None if absent."""
        if name not in self._tables:
            self._tables[name] = read_nuscenes_table(self.data_root, self.export.version_dir, name)
        return self._tables[name]

    def ext(self, name: str) -> pd.DataFrame | None:
        """Extension table, all partitions concatenated (cached), None if absent."""
        if name not in self._ext:
            self._ext[name] = read_ext_table(self.data_root, name)
        return self._ext[name]

    def by_token(self, name: str) -> dict[str, dict]:
        """Rows of a JSON table indexed by token (empty if absent)."""
        return {row["token"]: row for row in (self.table(name) or [])}

    def scene_names(self) -> dict[str, str]:
        """Scene token -> scene name."""
        return {s["token"]: s["name"] for s in (self.table("scene") or [])}

    def ego_actor_ids(self) -> dict[str, int]:
        """Scene name -> ego actor id (from ext/agent_state)."""
        agents = self.ext("agent_state")
        if agents is None:
            return {}
        names = self.scene_names()
        ego = agents[agents["is_ego"]].drop_duplicates("scene_token")
        return {names.get(t, t): int(a) for t, a in zip(ego["scene_token"], ego["actor_id"])}

    def agent_actor_ids(self) -> dict[str, set[int]]:
        """Scene name -> actor ids of all agents (ego included)."""
        agents = self.ext("agent_state")
        if agents is None:
            return {}
        names = self.scene_names()
        return {names.get(t, t): set(g["actor_id"].astype(int)) for t, g in agents.groupby("scene_token")}

    def evidence_path(self, file_name: str) -> Path:
        """Path for an evidence file (folder created)."""
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        return self.evidence_dir / file_name
