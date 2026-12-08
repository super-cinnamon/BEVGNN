"""
seeding.py

Seeds every random number generator used in the project (Python, NumPy, PyTorch) so
that runs are reproducible.

Inputs : integer seed
Outputs: none (global RNG state)
Used by: scripts, training/loop.py, generation/
"""
from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int) -> None:
    """
    Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: integer seed, from the task's config.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # PyTorch is optional for the data-only tasks.
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_rng(seed: int) -> np.random.Generator:
    """
    Return an independent NumPy generator, preferred over global state in library code.

    Args:
        seed: integer seed.

    Returns:
        `np.random.Generator` seeded with `seed`.
    """
    return np.random.default_rng(seed)
