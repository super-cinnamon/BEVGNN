"""OpenDRIVE geometry sampling, lanes and raster painting with hand-computed values."""
import numpy as np

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.geometry.frames import level_ego_pose
from ptw_risk.export.bev_maps.map_layers import build_map_layers
from ptw_risk.export.bev_maps.rasterize_xodr import rasterize_sample
from ptw_risk.export.bev_maps.validity import class_validity, decode_validity, validity_raster
from ptw_risk.export.bev_maps.xodr_geometry import arc_local, param_poly3_local, spiral_local
from ptw_risk.export.bev_maps.xodr_lanes import eval_poly3
from ptw_risk.export.bev_maps.xodr_parse import Poly3, parse_xodr_text
from ptw_risk.export.config_schema import load_export_config
from tests.export.synthetic_raw import XODR

CLASSES = ["driveable", "road_line", "road_edge", "crosswalk", "walkway", "background"]


def test_arc_quarter_circle():
    radius = 10.0
    u, v, h = arc_local(np.array([np.pi / 2 * radius]), 1.0 / radius)
    assert np.allclose([u[0], v[0], h[0]], [10.0, 10.0, np.pi / 2])


def test_spiral_with_constant_curvature_matches_arc():
    ds = np.linspace(0, 5, 6)
    u, v, _ = spiral_local(ds, 0.1, 0.1, 5.0)
    ua, va, _ = arc_local(ds, 0.1)
    assert np.allclose(u, ua, atol=1e-4) and np.allclose(v, va, atol=1e-4)


def test_param_poly3_straight():
    p = {"aU": 0, "bU": 10, "cU": 0, "dU": 0, "aV": 0, "bV": 0, "cV": 0, "dV": 0, "pRange": "normalized"}
    u, v, h = param_poly3_local(np.array([5.0]), p, 10.0)
    assert np.allclose([u[0], v[0], h[0]], [5.0, 0.0, 0.0])


def test_eval_poly3_piecewise():
    recs = [Poly3(0, 1, 0, 0, 0), Poly3(10, 2, 1, 0, 0)]
    assert np.allclose(eval_poly3(recs, np.array([5.0, 12.0])), [1.0, 4.0])


def test_lane_polygons_and_raster():
    layers = build_map_layers(parse_xodr_text(XODR), load_export_config().bev)
    lane1 = next(ln for ln in layers.lanes if ln.lane_id == 1)
    assert np.isclose(lane1.polygon.area, 100 * 3.5)
    assert np.isclose(lane1.polygon.bounds[1], -20.0) and np.isclose(lane1.polygon.bounds[3], -16.5)
    grid = BevGrid(-3.0, 3.0, -3.0, 3.0, 0.5)  # 12 x 12 cells around (50, -18.25)
    raster = rasterize_sample(layers, level_ego_pose(50.0, -18.25, 0.0, 0.0), grid, CLASSES, "background",
                              load_export_config().bev)
    # Ego in the middle of lane 1: centre line 1.75 m to the right (y = -1.75 -> col ~ 9.5).
    assert raster[6, 6] == 0
    assert (raster[:, 9] == 1).all() or (raster[:, 10] == 1).all()


def test_validity_bits():
    valid = class_validity(None, CLASSES, "background")
    assert valid == [False] * 5 + [True]
    raster = validity_raster(valid, BevGrid(0, 1, 0, 1, 0.5))
    assert decode_validity(raster, 6)[:, 0, 0].tolist() == valid
