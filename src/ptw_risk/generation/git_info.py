"""
git_info.py

Commit hash of the generator code, recorded in every scene_meta.json (spec §5.3).

Inputs : repository root
Outputs: commit hash string ("unknown" outside a git checkout)
Used by: generation/generate_scene.py
"""
from __future__ import annotations

import subprocess

from ptw_risk.common.config import REPO_ROOT


def generator_commit() -> str:
    """Current HEAD commit, with a '+dirty' suffix when there are uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if dirty else "")
