"""
agent_state.py

Builds and writes the `agent_state` extension table: every actor at every sample (no
radius limit), including the ego (is_ego = True, category ego.motorcycle), in the global
right-handed frame. Pedestrian kinematics are recomputed from positions (spec §6.2).

Inputs : RawScene, selected frames, categories config, export config
Outputs: AGENT_STATE_COLUMNS DataFrame; ext/agent_state/<scene>.parquet
Used by: export_scene.py; consumed by labels/, nuscenes_tables/sample_annotation.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ptw_risk.common.dataset_config import CategoriesConfig, fine_class_of_blueprint
from ptw_risk.common.schemas import AGENT_STATE_COLUMNS, EGO_CATEGORIES
from ptw_risk.common.tokens import instance_token, sample_token
from ptw_risk.export.actor_conversion import ActorState, convert_actor
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.ext_tables.ext_io import write_ext_table
from ptw_risk.export.kinematics_fix import fix_kinematics
from ptw_risk.export.raw_reader import RawScene

US_PER_S = 1e6
TABLE = "agent_state"


def actor_category(state: ActorState, ego_id: int, categories: CategoriesConfig) -> str | None:
    """Fine class of an actor; the ego gets `ego.motorcycle`; None for non-agents (props)."""
    if state.actor_id == ego_id:
        return EGO_CATEGORIES[0]
    return fine_class_of_blueprint(state.type_id, categories)


def actor_row(state: ActorState, category: str, scene_name: str, frame: dict[str, Any], ego_id: int) -> dict:
    """One AGENT_STATE_COLUMNS row (box centre position, global frame)."""
    return {
        "scene_token": None, "sample_token": sample_token(scene_name, frame["frame"]), "frame": int(frame["frame"]),
        "t_us": int(round(frame["t_s"] * US_PER_S)), "instance_token": instance_token(scene_name, state.actor_id),
        "actor_id": state.actor_id, "category": category, "is_ego": state.actor_id == ego_id,
        "x_m": state.center_m[0], "y_m": state.center_m[1], "z_m": state.center_m[2],
        "yaw_rad": state.yaw_rad, "pitch_rad": state.pitch_rad, "roll_rad": state.roll_rad,
        "vx_mps": state.vel_mps[0], "vy_mps": state.vel_mps[1], "vz_mps": state.vel_mps[2],
        "ax_mps2": state.acc_mps2[0], "ay_mps2": state.acc_mps2[1], "az_mps2": state.acc_mps2[2],
        "yaw_rate_rps": state.yaw_rate_rps,
        "w_m": state.size_wlh_m[0], "l_m": state.size_wlh_m[1], "h_m": state.size_wlh_m[2],
    }


def frame_rows(scene: RawScene, frame: dict[str, Any], categories: CategoriesConfig) -> list[dict]:
    """Rows of all agents (actors with a known category) in one frame."""
    rows = []
    for raw in frame["actors"]:
        state = convert_actor(raw)
        category = actor_category(state, scene.ego_actor_id, categories)
        if category is not None:
            rows.append(actor_row(state, category, scene.name, frame, scene.ego_actor_id))
    return rows


def build_agent_state(scene: RawScene, frames: list[dict[str, Any]], categories: CategoriesConfig,
                      cfg: ExportConfig, scene_tok: str) -> pd.DataFrame:
    """
    The agent_state table of one scene.

    Args:
        scene:      raw scene.
        frames:     selected sample frames (raw_reader.select_sample_frames).
        categories: categories config.
        cfg:        export config.
        scene_tok:  scene token.

    Returns:
        DataFrame with AGENT_STATE_COLUMNS, one row per agent per sample.
    """
    rows = [row for frame in frames for row in frame_rows(scene, frame, categories)]
    df = pd.DataFrame(rows, columns=AGENT_STATE_COLUMNS)
    df["scene_token"] = scene_tok
    return fix_kinematics(df, cfg.derive_kinematics_for)


def write_agent_state(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/agent_state/<scene>.parquet."""
    return write_ext_table(df, AGENT_STATE_COLUMNS, data_root, TABLE, scene_name)
