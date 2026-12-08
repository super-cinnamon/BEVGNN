"""
lane.py

Builds and writes the `lane` extension table (spec §6.3): for each annotation (agent at a
sample, ego excluded) the OpenDRIVE road id, lane id, lane type and junction flag of the
lane polygon containing the box centre. Agents outside every lane get road_id "-1",
lane_id 0, lane_type "none".

Inputs : agent_state DataFrame (global frame), MapLayers (or None)
Outputs: LANE_COLUMNS DataFrame; ext/lane/<scene>.parquet
Used by: export_scene.py; consumed by labels/actions.py, graphs/lane_relation.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from shapely.geometry import Point

from ptw_risk.common.schemas import LANE_COLUMNS
from ptw_risk.export.bev_maps.map_layers import MapLayers
from ptw_risk.export.ext_tables.ext_io import write_ext_table

TABLE = "lane"
NO_ROAD, NO_LANE, NO_TYPE = "-1", 0, "none"


def lookup_lane(layers: MapLayers | None, x_m: float, y_m: float) -> tuple[str, int, str, bool]:
    """
    Lane containing a global point. Several lanes may overlap in junctions; the first
    containing lane by tree order is used.

    Returns:
        (road_id, lane_id, lane_type, is_junction).
    """
    if layers is None or layers.lane_tree is None:
        return NO_ROAD, NO_LANE, NO_TYPE, False
    point = Point(x_m, y_m)
    for index in layers.lane_tree.query(point, predicate="intersects"):
        lane = layers.lanes[int(index)]
        return lane.road_id, lane.lane_id, lane.lane_type, lane.in_junction
    return NO_ROAD, NO_LANE, NO_TYPE, False


def build_lanes(agent_state: pd.DataFrame, layers: MapLayers | None) -> pd.DataFrame:
    """Lane table of one scene (non-ego rows of agent_state)."""
    agents = agent_state[~agent_state["is_ego"]]
    rows = []
    for row in agents.itertuples(index=False):
        road_id, lane_id, lane_type, junction = lookup_lane(layers, row.x_m, row.y_m)
        rows.append({"sample_token": row.sample_token, "instance_token": row.instance_token, "road_id": str(road_id),
                     "lane_id": int(lane_id), "lane_type": lane_type, "is_junction": bool(junction)})
    return pd.DataFrame(rows, columns=LANE_COLUMNS)


def write_lanes(df: pd.DataFrame, data_root: Path, scene_name: str) -> Path:
    """Write ext/lane/<scene>.parquet."""
    return write_ext_table(df, LANE_COLUMNS, data_root, TABLE, scene_name)
