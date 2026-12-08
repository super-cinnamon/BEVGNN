"""
params.py

Samples one concrete set of scenario parameters from the ranges of a scenario YAML
(configs/carla/scenarios/<type>.yaml), and the per-scene choices (town, weather, density).

Inputs : ScenarioConfig / lists of options, a seeded NumPy generator
Outputs: dict name -> value (float for ranges, the chosen item for choices)
Used by: generation/scenario_runner.py, generation/generate_scene.py
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ptw_risk.generation.config_schema import ParamSpec, ScenarioConfig


def sample_param(spec: ParamSpec, rng: np.random.Generator) -> Any:
    """
    Draw one value: uniform in [min, max], or uniformly among `choices`.

    Args:
        spec: parameter specification.
        rng:  seeded generator.

    Returns:
        float (range) or the chosen item (choices).
    """
    if spec.choices is not None:
        return spec.choices[int(rng.integers(len(spec.choices)))]
    if spec.min is None or spec.max is None:
        raise ValueError(f"parameter spec needs min/max or choices: {spec}")
    return float(rng.uniform(spec.min, spec.max))


def sample_scenario_params(cfg: ScenarioConfig, rng: np.random.Generator) -> dict[str, Any]:
    """
    Draw every parameter of a scenario, in the YAML order (so a seed is reproducible).

    Args:
        cfg: scenario config.
        rng: seeded generator.

    Returns:
        dict parameter name -> value.
    """
    return {name: sample_param(spec, rng) for name, spec in cfg.params.items()}


def choose(options: list[Any], rng: np.random.Generator) -> Any:
    """Uniformly pick one item of a non-empty list."""
    if not options:
        raise ValueError("cannot choose from an empty list")
    return options[int(rng.integers(len(options)))]


def time_of_day_of_preset(preset: str, keywords: dict[str, str], default: str) -> str:
    """
    Time of day of a CARLA weather preset from its name.

    Example:
        >>> time_of_day_of_preset("WetCloudyNight", {"Night": "night"}, "day")
        'night'
    """
    for keyword, time_of_day in keywords.items():
        if keyword in preset:
            return time_of_day
    return default
