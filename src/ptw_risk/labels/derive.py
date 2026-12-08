"""
derive.py

Top-level label derivation for a whole agent_state table (all scenes): action labels and
pair labels (spec §7). Labels are recomputed from agent_state by this versioned code
(labels.yaml: label_version), never stored as fixed truth.

Inputs : agent_state (AGENT_STATE_COLUMNS), optional lane and event tables, LabelsConfig
Outputs: (actions [ACTION_COLUMNS], pair labels [PAIR_LABEL_COLUMNS])
Used by: labels/run.py (scripts/derive_labels.py)
"""
from __future__ import annotations

import pandas as pd

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.schemas import ACTION_COLUMNS, PAIR_LABEL_COLUMNS
from ptw_risk.labels.actions import compute_actions
from ptw_risk.labels.config_schema import LabelsConfig
from ptw_risk.labels.lane_arrays import build_lane_arrays
from ptw_risk.labels.pair_future import compute_pair_labels
from ptw_risk.labels.scene_arrays import build_scene_arrays

log = get_logger(__name__)


def derive_scene_labels(rows: pd.DataFrame, lane: pd.DataFrame | None, cfg: LabelsConfig,
                        events: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Actions and pair labels of one scene (rows = its agent_state rows)."""
    scene = build_scene_arrays(rows)
    actions = compute_actions(scene, build_lane_arrays(scene, lane), cfg)
    pairs = compute_pair_labels(scene, cfg, events)
    return actions, pairs


def derive_labels(agent_state: pd.DataFrame, lane: pd.DataFrame | None, cfg: LabelsConfig,
                  events: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Derive action and pair labels for every scene.

    Args:
        agent_state: every actor at every sample (global frame), ego included.
        lane:        lane table or None (lane-based actions are then never assigned).
        cfg:         labels config.
        events:      event table or None (collision-sensor events mark ego collisions).

    Returns:
        (actions, pair_labels) DataFrames.
    """
    all_actions, all_pairs = [], []
    for scene_token, rows in agent_state.groupby("scene_token", sort=True):
        actions, pairs = derive_scene_labels(rows, lane, cfg, events)
        log.info("scene %s: %d action rows, %d pair rows", scene_token, len(actions), len(pairs))
        all_actions.append(actions)
        all_pairs.append(pairs)
    actions = pd.concat(all_actions, ignore_index=True) if all_actions else pd.DataFrame(columns=ACTION_COLUMNS)
    pairs = pd.concat(all_pairs, ignore_index=True) if all_pairs else pd.DataFrame(columns=PAIR_LABEL_COLUMNS)
    return actions, pairs
