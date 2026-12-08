"""Tests for equirect.py (spec §21: round trip, seam wrapping, forward/left/right positions)."""
import numpy as np

from ptw_risk.common.geometry.equirect import (direction_to_lonlat, lonlat_to_pixel, pixel_to_direction,
                                               project_points_equirect, unwrap_u_span)

W, H = 2000, 1000


def test_forward_left_right_back_positions():
    dirs = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    uv, _ = project_points_equirect(dirs, W, H)
    assert np.allclose(uv[0], [W / 2, H / 2])  # forward
    assert np.allclose(uv[1], [W / 4, H / 2])  # left
    assert np.allclose(uv[2], [3 * W / 4, H / 2])  # right
    assert np.isclose(uv[3, 0] % W, 0.0)  # back sits on the seam
    assert np.isclose(uv[4, 1], 0.0)  # straight up -> top row


def test_round_trip():
    rng = np.random.default_rng(0)
    uv = np.stack([rng.uniform(0, W, 50), rng.uniform(1, H - 1, 50)], axis=1)
    uv_back, _ = project_points_equirect(pixel_to_direction(uv, W, H) * 3.0, W, H)
    assert np.allclose(uv_back, uv)


def test_seam_wrapping():
    lon = np.array([np.pi - 0.01, -np.pi + 0.01])  # just left and just right of "behind"
    uv = lonlat_to_pixel(lon, np.zeros(2), W, H)
    assert uv[0, 0] < 10 and uv[1, 0] > W - 10
    u1, u2 = unwrap_u_span(uv[:, 0], W)
    assert u1 > W - 10 and u2 > W and u2 - u1 < 20


def test_unwrap_without_seam():
    assert unwrap_u_span(np.array([100.0, 300.0, 200.0]), W) == (100.0, 300.0)


def test_range_is_straight_line_distance():
    _, rng_m = project_points_equirect(np.array([[3.0, 4.0, 0.0]]), W, H)
    assert np.isclose(rng_m[0], 5.0)
    lon, lat = direction_to_lonlat(np.array([[1.0, 1.0, 0.0]]))
    assert np.isclose(lon[0], np.pi / 4) and np.isclose(lat[0], 0.0)
