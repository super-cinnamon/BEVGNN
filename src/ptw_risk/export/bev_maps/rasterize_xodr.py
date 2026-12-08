"""
rasterize_xodr.py

Per-sample ego-centred BEV class rasters (spec §6.4): x in [-30, 30] m, y in [-15, 15] m,
0.15 m cells, classes of configs/dataset/bev_map.yaml. Geometry near the ego is selected
with STR-trees, moved into the ego frame and painted with OpenCV (polygons filled, lines
drawn with a metric width). Classes are painted in `bev.paint_order`, later overwriting
earlier; untouched cells are background.

Inputs : MapLayers (global frame), ego pose [4, 4], BevGrid, class list, BEV config
Outputs: uint8 raster [rows, cols] of class indices
Used by: export_scene.py
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Point

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.geometry.frames import global_to_ego
from ptw_risk.export.bev_maps.map_layers import ROAD_EDGE, ROAD_LINE, MapLayers
from ptw_risk.export.config_schema import BevConfig

SUBPIXEL_BITS = 4                 # cv2 fixed-point coordinates: 1/16 pixel precision
SUBPIXEL_SCALE = 1 << SUBPIXEL_BITS
LINE_CLASSES = (ROAD_LINE, ROAD_EDGE)


def grid_radius_m(grid: BevGrid) -> float:
    """Distance from the ego to the farthest grid corner, metres."""
    return float(np.hypot(max(abs(grid.x_min_m), abs(grid.x_max_m)), max(abs(grid.y_min_m), abs(grid.y_max_m))))


def nearby(layers: MapLayers, name: str, pose: np.ndarray, radius_m: float) -> list:
    """Geometries of one class layer within `radius_m` of the ego origin (global frame)."""
    tree = layers.trees.get(name)
    if tree is None:
        return []
    area = Point(pose[0, 3], pose[1, 3]).buffer(radius_m)
    return [layers.geometries[name][i] for i in tree.query(area)]


def to_pixels(coords_global: np.ndarray, pose: np.ndarray, grid: BevGrid) -> np.ndarray:
    """
    Global xy [N, 2] -> fixed-point OpenCV points [N, 2] (col, row) * 2^SUBPIXEL_BITS.
    """
    pts = np.concatenate([coords_global[:, :2], np.zeros((len(coords_global), 1))], axis=1)
    ego_xy = global_to_ego(pose, pts)[:, :2]
    cols = (grid.y_max_m - ego_xy[:, 1]) / grid.resolution_m
    rows = (grid.x_max_m - ego_xy[:, 0]) / grid.resolution_m
    return np.round(np.stack([cols, rows], axis=1) * SUBPIXEL_SCALE).astype(np.int32)


def paint_areas(raster: np.ndarray, geoms: list, value: int, pose: np.ndarray, grid: BevGrid) -> None:
    """Fill polygons (or multipolygons) with `value`, in place."""
    for geom in geoms:
        for poly in getattr(geom, "geoms", [geom]):
            pts = to_pixels(np.asarray(poly.exterior.coords), pose, grid)
            cv2.fillPoly(raster, [pts], int(value), lineType=cv2.LINE_8, shift=SUBPIXEL_BITS)


def paint_lines(raster: np.ndarray, geoms: list, value: int, width_px: int, pose: np.ndarray, grid: BevGrid) -> None:
    """Draw line strings with `value` and thickness `width_px`, in place."""
    for geom in geoms:
        pts = to_pixels(np.asarray(geom.coords), pose, grid)
        cv2.polylines(raster, [pts], False, int(value), thickness=width_px, shift=SUBPIXEL_BITS)


def line_width_px(name: str, cfg: BevConfig, grid: BevGrid) -> int:
    """Painted width of a line class, at least one cell."""
    width_m = cfg.edge_width_m if name == ROAD_EDGE else cfg.line_width_m
    return max(1, int(round(width_m / grid.resolution_m)))


def rasterize_sample(layers: MapLayers, pose: np.ndarray, grid: BevGrid, classes: list[str],
                     background: str, cfg: BevConfig) -> np.ndarray:
    """
    BEV class raster of one sample.

    Args:
        layers:     map layers (global frame).
        pose:       [4, 4] global-from-ego pose (level).
        grid:       BEV grid.
        classes:    class names (index = raster value).
        background: background class name.
        cfg:        BEV export config.

    Returns:
        raster: [rows, cols] uint8 class indices.
    """
    raster = np.full(grid.shape, classes.index(background), dtype=np.uint8)
    radius_m = grid_radius_m(grid) + cfg.query_margin_m
    for name in cfg.paint_order:
        geoms = nearby(layers, name, pose, radius_m)
        if name in LINE_CLASSES:
            paint_lines(raster, geoms, classes.index(name), line_width_px(name, cfg, grid), pose, grid)
        else:
            paint_areas(raster, geoms, classes.index(name), pose, grid)
    return raster
