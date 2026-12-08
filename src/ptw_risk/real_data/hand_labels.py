"""
hand_labels.py

Imports hand labels of real recordings (spec §18, §19.7):

1. Risky moments from a CSV with columns `scene_name, t_start_s, t_end_s, event_type`
   -> `event` rows (common.schemas.EVENT_COLUMNS, source = "human") plus a `t_end_us`
   column holding the end of the labelled window.
2. Ego masks: PNGs named <frame:06d>.png with values 0 none, 1 ego_vehicle, 2 ego_rider
   -> copied to <real_root>/samples/EGO_360/<scene_name>/, with an index table.

Inputs : CSV path, ego-mask folder, RealDataConfig, real_root
Outputs: event DataFrame; ego-mask index DataFrame [sample_token, frame, filename,
         ego_vehicle_px, ego_rider_px]; files
Used by: real_data/ingest.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptw_risk.common.io.mask_io import read_mask, write_mask
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.schemas import EVENT_COLUMNS
from ptw_risk.common.tokens import sample_token, scene_token
from ptw_risk.real_data.config_schema import RealDataConfig
from ptw_risk.real_data.write_tables import t_us

log = get_logger(__name__)

LABEL_CSV_COLUMNS = ["scene_name", "t_start_s", "t_end_s", "event_type"]
EGO_MASK_CHANNEL = "EGO_360"
EGO_VEHICLE_VALUE, EGO_RIDER_VALUE = 1, 2


def nearest_frame(t_s: float, sample_rate_hz: float) -> int:
    """Index of the frame closest to time `t_s` (frame k is at k / rate)."""
    return int(round(t_s * sample_rate_hz))


def events_from_labels(labels: pd.DataFrame, cfg: RealDataConfig) -> pd.DataFrame:
    """
    Event rows for labelled risky moments.

    Args:
        labels: DataFrame with LABEL_CSV_COLUMNS (times in seconds since video start).
        cfg:    real-data config (sample rate, event source).

    Returns:
        DataFrame with EVENT_COLUMNS + ["t_end_us"].
    """
    missing = set(LABEL_CSV_COLUMNS) - set(labels.columns)
    if missing:
        raise ValueError(f"hand-label CSV misses columns {sorted(missing)}")
    rows = [{"scene_token": scene_token(r.scene_name), "event_type": r.event_type, "t_us": int(t_us(r.t_start_s)),
             "sample_token": sample_token(r.scene_name, nearest_frame(r.t_start_s, cfg.sample_rate_hz)),
             "participants": "", "source": cfg.event_source, "t_end_us": int(t_us(r.t_end_s))}
            for r in labels.itertuples()]
    return pd.DataFrame(rows, columns=EVENT_COLUMNS + ["t_end_us"])


def read_label_csv(path: Path, cfg: RealDataConfig) -> pd.DataFrame:
    """Read a hand-label CSV and convert it to event rows."""
    return events_from_labels(pd.read_csv(path), cfg)


def check_mask_values(mask: np.ndarray, allowed: list[int], name: str) -> None:
    """Fail when a mask contains values other than the allowed ego labels."""
    bad = set(np.unique(mask).tolist()) - set(allowed)
    if bad:
        raise ValueError(f"ego mask {name} has unexpected values {sorted(bad)}; allowed {allowed}")


def import_ego_masks(mask_dir: Path, scene_name: str, cfg: RealDataConfig, real_root: Path) -> pd.DataFrame:
    """
    Validate and copy hand-labelled ego masks of one recording.

    Returns:
        Index DataFrame [sample_token, frame, filename, ego_vehicle_px, ego_rider_px];
        filename is relative to real_root.
    """
    rows = []
    for path in sorted(Path(mask_dir).glob("*.png")):
        mask = read_mask(path)
        check_mask_values(mask, cfg.ego_mask_values, path.name)
        frame = int(path.stem)
        filename = Path("samples") / EGO_MASK_CHANNEL / scene_name / path.name
        write_mask(mask.astype(np.uint8), real_root / filename)
        rows.append({"sample_token": sample_token(scene_name, frame), "frame": frame, "filename": str(filename),
                     "ego_vehicle_px": int((mask == EGO_VEHICLE_VALUE).sum()),
                     "ego_rider_px": int((mask == EGO_RIDER_VALUE).sum())})
    log.info("imported %d ego masks for %s", len(rows), scene_name)
    return pd.DataFrame(rows, columns=["sample_token", "frame", "filename", "ego_vehicle_px", "ego_rider_px"])
