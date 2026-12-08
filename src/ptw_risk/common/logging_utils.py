"""
logging_utils.py

One place to configure Python logging for the whole package. Every module creates its
logger with `log = get_logger(__name__)`; scripts call `setup_logging()` once.

Inputs : log level name, optional log file path
Outputs: configured `logging` handlers
Used by: every module and every script in scripts/
"""
from __future__ import annotations

import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """
    Return the logger for a module.

    Args:
        name: module name, normally `__name__`.

    Returns:
        A standard `logging.Logger`.
    """
    return logging.getLogger(name)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """
    Configure the root logger once, for scripts.

    Args:
        level:    level name, e.g. "INFO" or "DEBUG".
        log_file: optional file that receives a copy of every record.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, handlers=handlers, force=True)
