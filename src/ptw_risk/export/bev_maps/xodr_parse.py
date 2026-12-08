"""
xodr_parse.py

Parses the parts of an OpenDRIVE (.xodr) file needed for BEV rasters and lane lookup:
plan-view geometries, lane offsets, lane sections (lane ids, types, width polynomials,
road marks), junction membership and crosswalk objects.

Not parsed (documented approximation): elevation, superelevation, lane borders
(<border> instead of <width>), lane heights, road-mark geometry details.

Inputs : .xodr file path or XML text
Outputs: list[Road] dataclasses
Used by: xodr_geometry.py, xodr_lanes.py, map_layers.py
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NO_MARK = "none"
NO_JUNCTION = "-1"


@dataclass
class Geometry:
    """One plan-view geometry record: start s, start pose, length, kind and its parameters."""

    s: float
    x: float
    y: float
    hdg: float
    length: float
    kind: str                         # line | arc | spiral | poly3 | paramPoly3
    params: dict[str, float | str] = field(default_factory=dict)


@dataclass
class Poly3:
    """Cubic a + b ds + c ds^2 + d ds^3, valid from `s` (absolute or section-relative)."""

    s: float
    a: float
    b: float
    c: float
    d: float


@dataclass
class Lane:
    """One lane of a lane section; id > 0 left of the reference line, id < 0 right."""

    lane_id: int
    lane_type: str
    widths: list[Poly3]
    has_mark: bool


@dataclass
class LaneSection:
    """Lane section starting at `s`."""

    s: float
    left: list[Lane]        # ordered by id 1, 2, 3 ... (outward)
    right: list[Lane]       # ordered by id -1, -2, -3 ... (outward)
    center_mark: bool


@dataclass
class CrosswalkObject:
    """Crosswalk outline: corners either local (u, v) around the object or road (s, t)."""

    s: float
    t: float
    hdg: float
    corners: np.ndarray     # [N, 2]
    road_coords: bool       # True: corners are (s, t); False: local (u, v)


@dataclass
class Road:
    """One OpenDRIVE road."""

    road_id: str
    length: float
    junction: str
    geometries: list[Geometry]
    lane_offsets: list[Poly3]
    sections: list[LaneSection]
    crosswalks: list[CrosswalkObject]

    @property
    def in_junction(self) -> bool:
        """True for connecting roads inside a junction."""
        return self.junction != NO_JUNCTION


def fattr(elem: ET.Element, name: str, default: float = 0.0) -> float:
    """Float attribute with a default."""
    return float(elem.get(name, default))


def parse_poly3(elem: ET.Element, s_key: str) -> Poly3:
    """Poly3 record from an element with a, b, c, d and an s / sOffset attribute."""
    return Poly3(fattr(elem, s_key), fattr(elem, "a"), fattr(elem, "b"), fattr(elem, "c"), fattr(elem, "d"))


def parse_geometry(elem: ET.Element) -> Geometry:
    """One <geometry> element (first child gives the kind)."""
    child = list(elem)[0]
    params: dict[str, float | str] = {}
    for key, value in child.attrib.items():
        try:
            params[key] = float(value)
        except ValueError:
            params[key] = value
    return Geometry(fattr(elem, "s"), fattr(elem, "x"), fattr(elem, "y"), fattr(elem, "hdg"),
                    fattr(elem, "length"), child.tag, params)


def lane_has_mark(lane_elem: ET.Element) -> bool:
    """True if the lane's first road mark is drawn (type other than 'none')."""
    mark = lane_elem.find("roadMark")
    return mark is not None and mark.get("type", NO_MARK) != NO_MARK


def parse_lane(lane_elem: ET.Element) -> Lane:
    """One <lane> element."""
    widths = [parse_poly3(w, "sOffset") for w in lane_elem.findall("width")]
    return Lane(int(lane_elem.get("id")), lane_elem.get("type", "none"), widths, lane_has_mark(lane_elem))


def parse_section(sec: ET.Element) -> LaneSection:
    """One <laneSection> element."""
    left = [parse_lane(e) for e in sec.findall("left/lane")]
    right = [parse_lane(e) for e in sec.findall("right/lane")]
    center = sec.find("center/lane")
    return LaneSection(fattr(sec, "s"), sorted(left, key=lambda ln: ln.lane_id),
                       sorted(right, key=lambda ln: -ln.lane_id),
                       center is not None and lane_has_mark(center))


def parse_crosswalk(obj: ET.Element) -> CrosswalkObject | None:
    """A crosswalk <object> with an outline, else None."""
    local = obj.findall("outline/cornerLocal") or obj.findall("outlines/outline/cornerLocal")
    road = obj.findall("outline/cornerRoad") or obj.findall("outlines/outline/cornerRoad")
    if local:
        corners, road_coords = [[fattr(c, "u"), fattr(c, "v")] for c in local], False
    elif road:
        corners, road_coords = [[fattr(c, "s"), fattr(c, "t")] for c in road], True
    else:
        return None
    return CrosswalkObject(fattr(obj, "s"), fattr(obj, "t"), fattr(obj, "hdg"), np.array(corners), road_coords)


def parse_road(road: ET.Element) -> Road:
    """One <road> element."""
    geoms = [parse_geometry(g) for g in road.findall("planView/geometry")]
    offsets = [parse_poly3(o, "s") for o in road.findall("lanes/laneOffset")]
    sections = [parse_section(s) for s in road.findall("lanes/laneSection")]
    crosswalks = [parse_crosswalk(o) for o in road.findall("objects/object") if o.get("type") == "crosswalk"]
    return Road(road.get("id"), fattr(road, "length"), road.get("junction", NO_JUNCTION), geoms, offsets,
                sorted(sections, key=lambda s: s.s), [c for c in crosswalks if c is not None])


def parse_xodr_text(text: str) -> list[Road]:
    """Parse OpenDRIVE XML text into roads."""
    return [parse_road(r) for r in ET.fromstring(text).findall("road")]


def parse_xodr(path: Path) -> list[Road]:
    """Parse an OpenDRIVE file into roads."""
    return parse_xodr_text(Path(path).read_text(encoding="utf-8"))
