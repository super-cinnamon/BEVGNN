"""
future_mask.py

Flags samples whose recorded future is shorter than the label horizon (spec §7). Pair
labels of such samples are incomplete and excluded by default.

Inputs : sample times [T] (seconds), horizon (seconds)
Outputs: [T] bool
Used by: labels/pair_future.py
"""
from __future__ import annotations

import numpy as np


def future_complete(t_s: np.ndarray, horizon_s: float, tolerance_s: float) -> np.ndarray:
    """
    True where the scene continues for at least `horizon_s` after the sample.

    Args:
        t_s:         [T] increasing sample times, seconds.
        horizon_s:   label horizon, seconds (labels.yaml: horizon_s).
        tolerance_s: slack for float times (labels.yaml: time_tolerance_s).

    Returns:
        [T] bool.

    Example:
        >>> future_complete(np.array([0.0, 1.0, 2.0]), 1.0, 0.01)
        array([ True,  True, False])
    """
    return (t_s[-1] - t_s) >= horizon_s - tolerance_s


def window_indices(t_s: np.ndarray, t_index: int, horizon_s: float, tolerance_s: float) -> np.ndarray:
    """
    Indices of the samples in [t, t + horizon] for the sample at `t_index`.

    Args:
        t_s:     [T] increasing sample times, seconds.
        t_index: index of the current sample.

    Returns:
        [K] int indices, starting with `t_index`.
    """
    end = np.searchsorted(t_s, t_s[t_index] + horizon_s + tolerance_s, side="right")
    return np.arange(t_index, end)
