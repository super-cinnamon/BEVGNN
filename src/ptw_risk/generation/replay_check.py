"""
replay_check.py

Checks that pass 2 (recorder replay) reproduces pass 1 (spec §5.1): the maximum actor
position deviation must stay below `world.replay_max_dev_m` and the crash timing must match
within `world.replay_max_crash_dt_s`. Also matches replayed actor ids to pass-1 ids
(CARLA's replayer spawns new actors with new ids).

Inputs : frames.jsonl.gz (pass 1), replay_frames.jsonl.gz (pass 2, written by pass2_render)
Outputs: ReplayReport (+ replay_check.json in the scene folder)
Used by: generation/generate_scene.py, generation/pass2_render.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ptw_risk.common import raw_format as rf
from ptw_risk.common.io.json_io import iter_jsonl, read_json, write_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import WorldConfig

log = get_logger(__name__)

REPLAY_FRAMES_FILE = "replay_frames.jsonl.gz"
REPLAY_META_FILE = "replay_meta.json"
REPLAY_CHECK_FILE = "replay_check.json"

# frame -> actor id -> [3] CARLA location, metres.
Positions = dict[int, dict[int, np.ndarray]]


@dataclass(frozen=True)
class ReplayReport:
    """Result of comparing pass 1 and pass 2 for one scene."""

    max_dev_m: float
    worst_frame: int
    worst_actor: int
    missing_actors: int
    crash_dt_s: Optional[float]
    passed: bool


def load_positions(frames_path: Path) -> Positions:
    """Actor locations per frame from a raw frames file (pass 1 or replay)."""
    positions: Positions = {}
    for frame in iter_jsonl(frames_path):
        positions[int(frame["frame"])] = {int(a["id"]): np.asarray(a["loc"], float) for a in frame["actors"]}
    return positions


def max_position_deviation(recorded: Positions, replayed: Positions) -> tuple[float, int, int, int]:
    """
    Largest distance between the same actor in both passes, over common frames.

    Args:
        recorded: pass-1 positions.
        replayed: pass-2 positions (already in pass-1 ids).

    Returns:
        (max_dev_m, worst_frame, worst_actor, missing_count); missing_count counts
        (frame, actor) pairs present in pass 1 but absent from the replay.
    """
    max_dev, worst_frame, worst_actor, missing = 0.0, -1, -1, 0
    for frame in sorted(set(recorded) & set(replayed)):
        for actor_id, loc in recorded[frame].items():
            if actor_id not in replayed[frame]:
                missing += 1
                continue
            dev = float(np.linalg.norm(loc - replayed[frame][actor_id]))
            if dev > max_dev:
                max_dev, worst_frame, worst_actor = dev, frame, actor_id
    return max_dev, worst_frame, worst_actor, missing


def crash_dt_s(recorded_frame: Optional[int], replayed_frame: Optional[int], fixed_delta_s: float) -> Optional[float]:
    """
    Crash timing difference in seconds; None if neither pass crashed, inf if only one did.
    """
    if recorded_frame is None and replayed_frame is None:
        return None
    if recorded_frame is None or replayed_frame is None:
        return float("inf")
    return abs(recorded_frame - replayed_frame) * fixed_delta_s


def match_replay_ids(recorded: list[dict[str, Any]], replayed: list[dict[str, Any]], max_dist_m: float) -> dict[int, int]:
    """
    Match replayed actors to pass-1 actors of the same blueprint by position (Hungarian).

    Args:
        recorded:   pass-1 actors [{id, type_id, loc}] at one frame.
        replayed:   replay actors [{id, type_id, loc}] at the same frame.
        max_dist_m: matches farther apart are rejected.

    Returns:
        dict replay id -> pass-1 id.
    """
    id_map: dict[int, int] = {}
    for type_id in {a["type_id"] for a in recorded}:
        rec = [a for a in recorded if a["type_id"] == type_id]
        rep = [a for a in replayed if a["type_id"] == type_id]
        if not rep:
            continue
        cost = np.linalg.norm(np.array([a["loc"] for a in rec])[:, None] - np.array([a["loc"] for a in rep])[None], axis=-1)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] <= max_dist_m:
                id_map[int(rep[j]["id"])] = int(rec[i]["id"])
    return id_map


def build_report(recorded: Positions, replayed: Positions, crash_frames: tuple[Optional[int], Optional[int]],
                 cfg: WorldConfig) -> ReplayReport:
    """Compare both passes and apply the thresholds of world.yaml."""
    max_dev, frame, actor, missing = max_position_deviation(recorded, replayed)
    dt = crash_dt_s(crash_frames[0], crash_frames[1], cfg.fixed_delta_seconds)
    passed = max_dev <= cfg.replay_max_dev_m and missing == 0 and (dt is None or dt <= cfg.replay_max_crash_dt_s)
    return ReplayReport(max_dev, frame, actor, missing, dt, passed)


def check_replay(scene_dir: Path, cfg: WorldConfig) -> ReplayReport:
    """
    Run the replay check of one scene and write replay_check.json.

    Expects frames.jsonl.gz, scene_meta.json (crash_frame) and the pass-2 files
    replay_frames.jsonl.gz and replay_meta.json ({"crash_frame": int | null}).
    """
    recorded = load_positions(scene_dir / rf.FRAMES_FILE)
    replayed = load_positions(scene_dir / REPLAY_FRAMES_FILE)
    crash_frames = (read_json(scene_dir / rf.SCENE_META_FILE)["crash_frame"],
                    read_json(scene_dir / REPLAY_META_FILE)["crash_frame"])
    report = build_report(recorded, replayed, crash_frames, cfg)
    write_json(asdict(report), scene_dir / REPLAY_CHECK_FILE)
    level = log.info if report.passed else log.error
    level("replay check %s: max dev %.3f m (frame %d, actor %d), missing %d, crash dt %s",
          scene_dir.name, report.max_dev_m, report.worst_frame, report.worst_actor,
          report.missing_actors, report.crash_dt_s)
    return report
