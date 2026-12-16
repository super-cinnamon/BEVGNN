"""
experiment_log.py

Optional experiment tracking with Weights & Biases. The API key is read from the
environment variable named in the config (default WANDB_TOKEN), loaded from the
repository's .env file with python-dotenv when present. wandb and python-dotenv are
imported lazily, so the rest of the project works without them when tracking is off.

Inputs : WandbConfig (configs/logging/wandb.yaml), run name, resolved configs, run directory
Outputs: a MetricSink that sends metric dicts to the wandb run (or None when disabled)
Used by: training/stage3_train.py (through training/loop.py LoopParts.sink)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ptw_risk.common.config import REPO_ROOT, load_config, to_dict
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class WandbConfig:
    """configs/logging/wandb.yaml."""

    enabled: bool
    project: str
    entity: str | None = None
    mode: str = "online"                 # online | offline | disabled
    token_env_var: str = "WANDB_TOKEN"
    dotenv_file: str = ".env"            # relative to the repository root
    tags: list[str] = field(default_factory=list)


class MetricSink(Protocol):
    """Anything that accepts metric dicts (the training loop only needs this)."""

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Record `metrics` at global step `step`."""


@dataclass
class WandbSink:
    """MetricSink backed by an open wandb run."""

    run: Any

    def log(self, metrics: dict[str, float], step: int) -> None:
        """Send one metric dict to wandb."""
        self.run.log(metrics, step=step)

    def flush(self, step: int) -> None:
        """
        Send everything logged at `step` now. wandb keeps a step open until a later step is
        logged, so a step followed by a long pause (e.g. waiting for a checkpoint) only shows
        up later; nothing more may be logged at `step` afterwards.
        """
        self.run.log({}, step=step, commit=True)

    def finish(self) -> None:
        """Close the wandb run (flushes pending data)."""
        self.run.finish()


def load_wandb_config(path: str = "logging/wandb.yaml") -> WandbConfig:
    """Load configs/logging/wandb.yaml."""
    return load_config(path, WandbConfig)


def login_from_env(cfg: WandbConfig) -> None:
    """
    Give wandb the key in `cfg.token_env_var`, after loading the .env file. The key goes in
    WANDB_API_KEY for this process only (wandb.login would also write it to ~/.netrc).
    Without that variable, wandb falls back to its own login (WANDB_API_KEY or ~/.netrc).
    """
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / cfg.dotenv_file)
    key = os.environ.get(cfg.token_env_var)
    if key:
        os.environ["WANDB_API_KEY"] = key
    else:
        log.warning("%s not set; using wandb's own credentials", cfg.token_env_var)


def start_wandb(cfg: WandbConfig, run_name: str, configs: dict[str, Any], out_dir: Path,
                resume_id: str | None = None) -> WandbSink | None:
    """
    Open a wandb run for one training run, or return None when tracking is disabled.

    Args:
        cfg:      wandb settings.
        run_name: run name (also the wandb run name).
        configs:  name -> resolved config dataclass, stored as the wandb run config.
        out_dir:  run directory (wandb files go in <out_dir>/wandb).
        resume_id: id of an existing run to continue (its next steps must be higher).

    Returns:
        WandbSink, or None.
    """
    if not cfg.enabled or cfg.mode == "disabled":
        return None
    import wandb

    if cfg.mode == "online":
        login_from_env(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(project=cfg.project, entity=cfg.entity, name=run_name, mode=cfg.mode, tags=cfg.tags,
                     config={k: to_dict(v) for k, v in configs.items()}, dir=str(out_dir),
                     id=resume_id, resume="must" if resume_id else None)
    log.info("wandb run %s (%s)", run.name, run.url if cfg.mode == "online" else cfg.mode)
    return WandbSink(run)
