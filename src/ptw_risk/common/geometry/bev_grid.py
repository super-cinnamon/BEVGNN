"""
bev_grid.py

Ego-centred BEV raster geometry (spec §6.4, configs/dataset/bev_map.yaml).
Array shape [rows, cols]: rows run along x (row 0 = x_max, forward at the top), cols along
y (col 0 = y_max, left on the left).

Inputs : ego-frame metric positions [N, 2] (metres), grid ranges and resolution
Outputs: cell indices, cell-centre coordinates, grid shape
Used by: export/bev_maps/, graphs/map_under_agent.py, perception/
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BevGrid:
    """Grid geometry: x / y ranges (metres, ego frame) and cell size (metres)."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    resolution_m: float

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols) = (along x, along y)."""
        rows = int(round((self.x_max_m - self.x_min_m) / self.resolution_m))
        cols = int(round((self.y_max_m - self.y_min_m) / self.resolution_m))
        return rows, cols


def grid_from_ranges(x_range_m: tuple[float, float], y_range_m: tuple[float, float], resolution_m: float) -> BevGrid:
    """Build a BevGrid from config ranges (e.g. `BevMapConfig` fields)."""
    return BevGrid(x_range_m[0], x_range_m[1], y_range_m[0], y_range_m[1], resolution_m)


def metric_to_cell(grid: BevGrid, xy_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cell indices of ego-frame points.

    Args:
        grid: BEV grid.
        xy_m: [N, 2] ego-frame (x, y), metres.

    Returns:
        rows: [N] int, cols: [N] int (clipped into the grid), inside: [N] bool.
    """
    rows_f = (grid.x_max_m - xy_m[:, 0]) / grid.resolution_m
    cols_f = (grid.y_max_m - xy_m[:, 1]) / grid.resolution_m
    n_rows, n_cols = grid.shape
    inside = (rows_f >= 0) & (rows_f < n_rows) & (cols_f >= 0) & (cols_f < n_cols)
    rows = np.clip(np.floor(rows_f).astype(int), 0, n_rows - 1)
    cols = np.clip(np.floor(cols_f).astype(int), 0, n_cols - 1)
    return rows, cols, inside


def cell_centres(grid: BevGrid) -> np.ndarray:
    """
    Ego-frame metric centre of every cell.

    Returns:
        xy_m: [rows, cols, 2], metres.
    """
    n_rows, n_cols = grid.shape
    x = grid.x_max_m - (np.arange(n_rows) + 0.5) * grid.resolution_m
    y = grid.y_max_m - (np.arange(n_cols) + 0.5) * grid.resolution_m
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return np.stack([xx, yy], axis=-1)
