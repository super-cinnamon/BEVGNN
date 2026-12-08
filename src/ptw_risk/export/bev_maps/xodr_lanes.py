"""
xodr_lanes.py

Lane geometry from OpenDRIVE: for each lane section, lane boundaries are the reference
line shifted laterally by laneOffset(s) plus the cumulative lane widths (left lanes
positive t, right lanes negative t). Each lane becomes a Shapely polygon (inner boundary
+ reversed outer boundary) with its road id, lane id, type and junction flag.

Inputs : Road (xodr_parse.py), sampling step (metres)
Outputs: LaneGeometry list, CenterLine list (global frame, metres)
Used by: map_layers.py, ext_tables/lane.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from ptw_risk.export.bev_maps.xodr_geometry import evaluate_reference, sample_s
from ptw_risk.export.bev_maps.xodr_parse import Lane, LaneSection, Poly3, Road

MIN_POLYGON_AREA_M2 = 1e-3


@dataclass
class LaneGeometry:
    """One lane of one section, global frame."""

    road_id: str
    lane_id: int
    lane_type: str
    in_junction: bool
    has_mark: bool
    inner_xy: np.ndarray      # [N, 2] boundary closer to the reference line
    outer_xy: np.ndarray      # [N, 2] outer boundary (carries the lane's road mark)
    polygon: Polygon


@dataclass
class SectionGeometry:
    """All lanes of one section plus the centre line (lane 0 boundary)."""

    left: list[LaneGeometry]
    right: list[LaneGeometry]
    center_xy: np.ndarray     # [N, 2]
    center_mark: bool


def eval_poly3(records: list[Poly3], s_m: np.ndarray, s_base: float = 0.0) -> np.ndarray:
    """
    Piecewise cubic: for each s, use the last record with start <= s - s_base.

    Args:
        records: Poly3 records (start s relative to s_base).
        s_m:     [N] positions, metres.
        s_base:  value subtracted from s before lookup (section start for widths).

    Returns:
        [N] values (0 when there are no records).
    """
    if not records:
        return np.zeros_like(s_m)
    local = s_m - s_base
    starts = np.array([r.s for r in records])
    index = np.clip(np.searchsorted(starts, local, side="right") - 1, 0, len(records) - 1)
    out = np.zeros_like(s_m)
    for ri in np.unique(index):
        r, mask = records[ri], index == ri
        ds = local[mask] - r.s
        out[mask] = r.a + r.b * ds + r.c * ds ** 2 + r.d * ds ** 3
    return out


def lateral_points(ref_xy: np.ndarray, heading: np.ndarray, t_m: np.ndarray) -> np.ndarray:
    """Points [N, 2] at lateral offset t [N] (positive left) from the reference line."""
    normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
    return ref_xy + normal * t_m[:, None]


def make_polygon(inner_xy: np.ndarray, outer_xy: np.ndarray) -> Polygon:
    """Lane polygon from its two boundaries; repaired with buffer(0) if self-intersecting."""
    poly = Polygon(np.concatenate([inner_xy, outer_xy[::-1]]))
    return poly if poly.is_valid else poly.buffer(0)


def side_lanes(road: Road, lanes: list[Lane], s_m: np.ndarray, sec_s: float, base_t: np.ndarray,
               ref: tuple[np.ndarray, np.ndarray], sign: float) -> list[LaneGeometry]:
    """Geometries of the lanes of one side, accumulating widths outward (sign +1 left, -1 right)."""
    out, inner_t = [], base_t
    for lane in lanes:
        outer_t = inner_t + sign * eval_poly3(lane.widths, s_m, sec_s)
        inner_xy, outer_xy = lateral_points(*ref, inner_t), lateral_points(*ref, outer_t)
        poly = make_polygon(inner_xy, outer_xy)
        if poly.area > MIN_POLYGON_AREA_M2:
            out.append(LaneGeometry(road.road_id, lane.lane_id, lane.lane_type, road.in_junction, lane.has_mark,
                                    inner_xy, outer_xy, poly))
        inner_t = outer_t
    return out


def section_geometry(road: Road, index: int, step_m: float) -> SectionGeometry:
    """Lane geometries of section `index` of a road."""
    section: LaneSection = road.sections[index]
    s_end = road.sections[index + 1].s if index + 1 < len(road.sections) else road.length
    s_m = sample_s(section.s, s_end, step_m)
    ref = evaluate_reference(road, s_m)
    offset_t = eval_poly3(road.lane_offsets, s_m)
    left = side_lanes(road, section.left, s_m, section.s, offset_t, ref, +1.0)
    right = side_lanes(road, section.right, s_m, section.s, offset_t, ref, -1.0)
    return SectionGeometry(left, right, lateral_points(*ref, offset_t), section.center_mark)


def road_sections(road: Road, step_m: float) -> list[SectionGeometry]:
    """Geometries of every lane section of a road (roads without geometry give [])."""
    if not road.geometries or road.length <= 0:
        return []
    return [section_geometry(road, i, step_m) for i in range(len(road.sections))]
