"""
mot_io.py

MOT file reading / writing for the tracking task. The implementation is shared with
export/ and lives in common/io/mot_io.py (spec §11: "shared with export/"); this module
re-exports it so tracking code imports from its own folder.

Inputs : see common/io/mot_io.py
Outputs: see common/io/mot_io.py
Used by: run_tracker.py, evaluation/tracking.py
"""
from __future__ import annotations

from ptw_risk.common.io.mot_io import MOT_COLUMNS, read_mot, write_mot

__all__ = ["MOT_COLUMNS", "read_mot", "write_mot"]
