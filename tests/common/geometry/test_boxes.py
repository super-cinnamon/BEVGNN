"""Tests for boxes3d.py and boxes2d.py (spec §21: corners, footprint gap, IoU360 on the seam)."""
import numpy as np

from ptw_risk.common.geometry.boxes2d import box_from_mask, iou_360_matrix, iou_matrix
from ptw_risk.common.geometry.boxes3d import box_corners, footprint_gap_m, footprint_polygon


def test_box_corners_axis_aligned():
    corners = box_corners(np.array([0.0, 0.0, 1.0]), np.array([2.0, 4.0, 2.0]), 0.0)
    assert np.allclose(corners[0], [2.0, 1.0, 0.0])  # front-left bottom
    assert np.allclose(corners.min(0), [-2, -1, 0]) and np.allclose(corners.max(0), [2, 1, 2])


def test_box_corners_rotated_90():
    corners = box_corners(np.zeros(3), np.array([2.0, 4.0, 2.0]), np.pi / 2)
    # Length now runs along y.
    assert np.allclose(corners.max(0)[:2], [1.0, 2.0])


def test_footprint_gap_two_known_boxes():
    # Car 4 m long at x = 0 (front at x = 2); motorbike 2 m long, 0.8 m wide at x = 5
    # (rear at x = 4). Gap = 2 m.
    car = footprint_polygon(np.array([0.0, 0.0]), 2.0, 4.0, 0.0)
    moto = footprint_polygon(np.array([5.0, 0.0]), 0.8, 2.0, 0.0)
    assert np.isclose(footprint_gap_m(car, moto), 2.0)


def test_footprint_gap_diagonal_and_overlap():
    a = footprint_polygon(np.array([0.0, 0.0]), 2.0, 2.0, 0.0)
    b = footprint_polygon(np.array([4.0, 5.0]), 2.0, 2.0, 0.0)  # corners (1,1) and (3,4)
    assert np.isclose(footprint_gap_m(a, b), np.hypot(2.0, 3.0))
    c = footprint_polygon(np.array([0.5, 0.0]), 2.0, 2.0, np.pi / 4)
    assert footprint_gap_m(a, c) == 0.0


def test_iou_basic():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[5, 0, 15, 10]], float)
    assert np.isclose(iou_matrix(a, b)[0, 0], 50 / 150)


def test_iou360_on_box_crossing_the_seam():
    W = 1000
    a = np.array([[980.0, 0.0, 1020.0, 10.0]])  # unwrapped: crosses the seam
    b = np.array([[0.0, 0.0, 20.0, 10.0]])  # same object seen on the left edge
    assert np.isclose(iou_matrix(a, b)[0, 0], 0.0)
    assert np.isclose(iou_360_matrix(a, b, W)[0, 0], 20 * 10 / (40 * 10))


def test_box_from_mask():
    mask = np.zeros((5, 6), bool)
    mask[1:3, 2:5] = True
    assert np.allclose(box_from_mask(mask), [2, 1, 5, 3])
    assert box_from_mask(np.zeros((3, 3), bool)) is None
