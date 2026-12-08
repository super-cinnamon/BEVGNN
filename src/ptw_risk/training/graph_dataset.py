"""
graph_dataset.py

Loads cached scene graphs for Stage 3 (spec §14, §16):
<paths.graph_root>/<format>/<model_ver>/<edge_rule>/<scene>.pt, each file holding a list
of PyG Data (one per sample). Selects scenes by split (splits.json in the data root:
{"<split>": [scene names]}) and by data fraction for learning curves, and applies the
query-vector ablation.

Inputs : paths, Stage3Config
Outputs: lists of PyG Data; DataLoaders
Used by: training/stage3_train.py, evaluation/benchmark_report.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def graph_cache_dir(graph_root: Path, fmt: str, model_ver: str, edge_rule: str) -> Path:
    """Folder of one graph cache (spec §14)."""
    return Path(graph_root) / fmt / model_ver / edge_rule


def split_scenes(splits_path: Path, split: str) -> list[str]:
    """Scene names of one split from splits.json."""
    splits = read_json(splits_path)
    if split not in splits:
        raise KeyError(f"{splits_path}: no split {split!r}; available {sorted(splits)}")
    return list(splits[split])


def select_fraction(scenes: list[str], fraction: float, seed: int) -> list[str]:
    """
    Seeded random subset of scenes (by scene, so samples of one scene stay together).

    Args:
        scenes:   scene names.
        fraction: in (0, 1]; at least one scene is kept.
        seed:     subset seed (the same seed gives nested subsets for growing fractions).
    """
    if fraction >= 1.0:
        return list(scenes)
    order = np.random.default_rng(seed).permutation(sorted(scenes))
    count = max(1, int(round(fraction * len(scenes))))
    return sorted(order[:count].tolist())


def load_scene_graphs(cache_dir: Path, scenes: list[str]) -> list[Data]:
    """Load and concatenate the graph lists of the given scenes (missing files are logged)."""
    graphs: list[Data] = []
    for scene in scenes:
        path = Path(cache_dir) / f"{scene}.pt"
        if not path.exists():
            log.warning("missing graph cache %s", path)
            continue
        graphs.extend(torch.load(path, map_location="cpu", weights_only=False))
    log.info("loaded %d graphs from %d scenes in %s", len(graphs), len(scenes), cache_dir)
    return graphs


def zero_query_vectors(graphs: list[Data], query_slice: tuple[int, int]) -> list[Data]:
    """
    Ablation "without query vectors": zero x_hist[..., start:stop] in place (spec §16).

    Args:
        graphs:      PyG Data with x_hist [N, T, F].
        query_slice: (start, stop) of the query vector in the node card.
    """
    start, stop = query_slice
    for graph in graphs:
        graph.x_hist[..., start:stop] = 0.0
    return graphs


def make_loader(graphs: list[Data], batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    """PyG DataLoader over a list of graphs."""
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
