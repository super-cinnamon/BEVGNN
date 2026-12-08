"""
validity.py

Per-class validity of the BEV rasters (spec §6.4): a class is valid when the map has
source data for it (e.g. Town01 / Town02 have no crosswalk polygons, so `crosswalk` is
invalid there and must be masked from the map loss). Background is always valid.

The validity raster has the shape of the class raster; bit k of each cell is 1 when class
k is valid in that cell (spatially uniform for now; kept as a raster so that per-cell
validity, e.g. outside the mapped area, can be added without a format change).

Inputs : MapLayers, class list, BEV grid
Outputs: list[bool] per class; uint8 bit-field raster [rows, cols]
Used by: export_scene.py, audit/map.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.export.bev_maps.map_layers import MapLayers

MAX_CLASSES_IN_UINT8 = 8


def class_validity(layers: MapLayers | None, classes: list[str], background: str) -> list[bool]:
    """
    Validity per class: background always; other classes when the map has geometry.

    Args:
        layers:     map layers, or None when no map is available (all but background invalid).
        classes:    class names.
        background: background class name.
    """
    return [name == background or (layers is not None and layers.has_data(name)) for name in classes]


def validity_raster(valid: list[bool], grid: BevGrid) -> np.ndarray:
    """uint8 raster [rows, cols] with bit k set when class k is valid."""
    if len(valid) > MAX_CLASSES_IN_UINT8:
        raise ValueError(f"{len(valid)} classes do not fit in a uint8 bit field")
    bits = sum(1 << k for k, ok in enumerate(valid) if ok)
    return np.full(grid.shape, bits, dtype=np.uint8)


def decode_validity(raster: np.ndarray, num_classes: int) -> np.ndarray:
    """Bool array [num_classes, rows, cols] from a validity raster."""
    return np.stack([(raster >> k) & 1 for k in range(num_classes)]).astype(bool)
