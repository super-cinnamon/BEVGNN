"""
map_layers.py

Turns parsed OpenDRIVE roads into per-class geometry layers in the global frame
(classes of configs/dataset/bev_map.yaml):

- driveable / walkway: lane polygons, by lane type (export.yaml bev.lane_type_classes)
- road_line: outer boundary of lanes with a road mark, and marked centre lines
- road_edge: outer boundary of the outermost driveable lane of each section side
- crosswalk: crosswalk object outlines

Inputs : list[Road], export config
Outputs: MapLayers (areas, lines, lanes) with Shapely STR-trees for spatial queries
Used by: rasterize_xodr.py, validity.py, ext_tables/lane.py, export_scene.py
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from ptw_risk.export.bev_maps.xodr_geometry import evaluate_reference
from ptw_risk.export.bev_maps.xodr_lanes import LaneGeometry, SectionGeometry, lateral_points, road_sections
from ptw_risk.export.bev_maps.xodr_parse import CrosswalkObject, Road
from ptw_risk.export.config_schema import BevConfig

DRIVEABLE, WALKWAY, ROAD_LINE, ROAD_EDGE, CROSSWALK = "driveable", "walkway", "road_line", "road_edge", "crosswalk"


@dataclass
class MapLayers:
    """Class name -> geometries (polygons for areas, line strings for lines), global frame."""

    geometries: dict[str, list] = field(default_factory=dict)
    lanes: list[LaneGeometry] = field(default_factory=list)
    trees: dict[str, STRtree] = field(default_factory=dict)
    lane_tree: STRtree | None = None

    def add(self, name: str, geom) -> None:
        """Append one geometry to a class layer."""
        self.geometries.setdefault(name, []).append(geom)

    def build_trees(self) -> None:
        """Build the STR-trees once all geometries are added."""
        self.trees = {k: STRtree(v) for k, v in self.geometries.items() if v}
        self.lane_tree = STRtree([lane.polygon for lane in self.lanes]) if self.lanes else None

    def has_data(self, name: str) -> bool:
        """True if the class layer holds at least one geometry."""
        return bool(self.geometries.get(name))


def side_edge(lanes: list[LaneGeometry], lane_classes: dict[str, str]) -> np.ndarray | None:
    """Outer boundary of the outermost driveable lane counted from the centre, if any."""
    edge = None
    for lane in lanes:
        if lane_classes.get(lane.lane_type) != DRIVEABLE:
            break
        edge = lane.outer_xy
    return edge


def add_section(layers: MapLayers, sec: SectionGeometry, lane_classes: dict[str, str]) -> None:
    """Add the lanes, marks and edges of one section to the layers."""
    for lane in sec.left + sec.right:
        layers.lanes.append(lane)
        cls = lane_classes.get(lane.lane_type)
        if cls is not None:
            layers.add(cls, lane.polygon)
        if lane.has_mark:
            layers.add(ROAD_LINE, LineString(lane.outer_xy))
    if sec.center_mark:
        layers.add(ROAD_LINE, LineString(sec.center_xy))
    for side in (sec.left, sec.right):
        edge = side_edge(side, lane_classes)
        if edge is not None:
            layers.add(ROAD_EDGE, LineString(edge))


def crosswalk_polygon(road: Road, cw: CrosswalkObject) -> Polygon:
    """Crosswalk outline in the global frame (local corners rotated by road + object heading)."""
    if cw.road_coords:
        xy, heading = evaluate_reference(road, cw.corners[:, 0])
        return Polygon(lateral_points(xy, heading, cw.corners[:, 1]))
    xy, heading = evaluate_reference(road, np.array([cw.s]))
    origin = lateral_points(xy, heading, np.array([cw.t]))[0]
    angle = heading[0] + cw.hdg
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return Polygon(cw.corners @ rot.T + origin)


def build_map_layers(roads: list[Road], cfg: BevConfig) -> MapLayers:
    """
    Class layers of a whole OpenDRIVE map.

    Args:
        roads: parsed roads.
        cfg:   BEV export config (sampling step, lane-type mapping).

    Returns:
        MapLayers with trees built.
    """
    layers = MapLayers()
    for road in roads:
        for sec in road_sections(road, cfg.sample_step_m):
            add_section(layers, sec, cfg.lane_type_classes)
        for cw in road.crosswalks:
            poly = crosswalk_polygon(road, cw)
            if poly.is_valid and poly.area > 0:
                layers.add(CROSSWALK, poly)
    layers.build_trees()
    return layers
