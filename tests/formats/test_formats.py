"""Tests for the format adapter (spec §9, §21 M3: round trips, positions, budget, density)."""
import dataclasses
import logging

import numpy as np
import pytest

from ptw_risk.formats.build_format import (build_format, build_format_frame, build_format_masks,
                                           plan_views_from_panorama, resample_views)
from ptw_risk.formats.config_schema import FORMAT_NAMES, load_budget, load_cube_source
from ptw_risk.formats.lean import apply_lean_correction
from ptw_risk.formats.pixel_density import check_views_density, cube_px_per_rad
from ptw_risk.formats.rays import view_rays
from ptw_risk.formats.resample import IMAGE, MASK
from ptw_risk.formats.virtual_sensors import ViewDef, load_views, total_pixels, virtual_sensor_rows

SMALL_FACE = 96


def small_cube():
    return dataclasses.replace(load_cube_source(), face_size_px=SMALL_FACE)


def small(view: ViewDef, scale: int = 8) -> ViewDef:
    """Same view geometry at 1/scale resolution (keeps tests fast)."""
    return dataclasses.replace(view, width_px=view.width_px // scale, height_px=view.height_px // scale)


def smooth_function(rays: np.ndarray) -> np.ndarray:
    """A smooth scalar field on the sphere, 3 channels: f = 100 + 50 x, 100 + 50 y, 100 + 50 z."""
    return (100.0 + 50.0 * rays).astype(np.float32)


def synth_faces(cube, fn):
    """Cube faces whose pixels hold fn(ray through the pixel centre)."""
    face_views = {name: ViewDef("cube", name, "pinhole", np.deg2rad(f.yaw_deg), np.deg2rad(f.pitch_deg),
                                np.deg2rad(cube.fov_deg), cube.face_size_px, cube.face_size_px, "")
                  for name, f in cube.faces.items()}
    return {name: fn(view_rays(v)) for name, v in face_views.items()}


@pytest.mark.parametrize("format_name", FORMAT_NAMES)
def test_analytic_round_trip(format_name):
    cube = small_cube()
    faces = synth_faces(cube, smooth_function)
    views = [small(v) for v in load_views(format_name)]
    out = build_format(faces, views, cube)
    for view in views:
        expected = smooth_function(view_rays(view))
        # Bilinear on a linear field is exact except where 2 faces meet (edge clamping): small error.
        assert np.median(np.abs(out[view.view] - expected)) < 0.5
        assert np.percentile(np.abs(out[view.view] - expected), 99) < 3.0


def test_face_assignment_positions_on_equirect():
    cube = small_cube()
    names = list(cube.faces)
    masks = {n: np.full((SMALL_FACE, SMALL_FACE), i, np.uint16) for i, n in enumerate(names)}
    view = small(load_views("equirect")[0], 10)
    W, H = view.width_px, view.height_px
    pano = build_format_masks(masks, [view], cube)["panorama"]
    face_at = lambda u, v: names[pano[int(v), int(u)]]
    assert face_at(W / 2, H / 2) == "F"       # forward at W/2
    assert face_at(W / 4, H / 2) == "L"       # left at W/4
    assert face_at(3 * W / 4, H / 2) == "R"   # right at 3W/4
    assert face_at(1, H / 2) == "B" and face_at(W - 1, H / 2) == "B"  # seam behind
    assert face_at(W / 2, 1) == "U" and face_at(W / 2, H - 2) == "D"


def test_panorama_source_round_trip():
    pano_view = small(load_views("equirect")[0], 8)
    pano = smooth_function(view_rays(pano_view))
    views = [small(v) for v in load_views("cube4")]
    plans = plan_views_from_panorama(views, pano_view.width_px, pano_view.height_px)
    out = resample_views({"panorama": pano}, plans, IMAGE)
    for view in views:
        assert np.median(np.abs(out[view.view] - smooth_function(view_rays(view)))) < 0.5
    masks = resample_views({"panorama": np.ones(pano.shape[:2], np.int32) * 7}, plans, MASK)
    assert all((m == 7).all() for m in masks.values())


@pytest.mark.parametrize("format_name", FORMAT_NAMES)
def test_budget_sizes(format_name):
    budget = load_budget()
    views = load_views(format_name, "budget")
    assert abs(total_pixels(views) - budget.total_pixels) / budget.total_pixels < budget.budget_tolerance
    assert len(load_views(format_name, "native")) == len(views)


def test_view_definitions():
    nus = {v.view: v for v in load_views("nuscenes6")}
    assert np.isclose(nus["front_left"].yaw_rad, np.deg2rad(55)) and np.isclose(nus["back"].hfov_rad, np.deg2rad(110))
    assert np.isclose(nus["front"].intrinsics()[0, 0], 448 / np.tan(np.deg2rad(35)))
    eq = load_views("equirect")[0]
    assert eq.intrinsics() is None and eq.view_tag == "<PANORAMA VIEW>"
    # VERIFY (spec §22): wide4 layout against external/360_object_tracking.
    wide = load_views("wide4")
    assert [round(np.rad2deg(v.yaw_rad)) for v in wide] == [0, 90, 180, -90]
    assert all(np.isclose(v.hfov_rad, np.deg2rad(120)) for v in wide)
    rows = virtual_sensor_rows(wide)
    assert len(rows) == 4 and set(rows.format) == {"wide4"}


def test_pixel_density_warning(caplog):
    cube = load_cube_source()
    with caplog.at_level(logging.WARNING):
        ratios = check_views_density(load_views("nuscenes6"), cube_px_per_rad(cube), cube.upsample_warn_ratio)
    assert np.isclose(cube_px_per_rad(cube), 512.0)
    assert np.isclose(ratios["front"], 640.0 / 512.0, atol=0.01)  # ~1.25x (spec §9.3)
    assert ratios["back"] < 1.0
    assert "upsampling" in caplog.text and "front_left" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        check_views_density(load_views("cube4"), cube_px_per_rad(cube), cube.upsample_warn_ratio)
    assert "upsampling" not in caplog.text


def test_calibrations_and_lean_identity():
    cube = small_cube()
    faces = synth_faces(cube, lambda r: (np.clip(r[..., :1], 0, 1) * 255).astype(np.uint8).repeat(3, -1))
    views = [small(v) for v in load_views("cube4")]
    frame = build_format_frame(faces, views, cube, (0.0, 0.0, 1.2))
    left = frame.calibrations["left"]
    assert np.allclose(left.pose_ego_from_cambody[:3, 3], [0, 0, 1.2])
    assert np.allclose(left.pose_ego_from_cambody[:3, 0], [0, 1, 0])  # camera forward = ego left
    assert frame.images["front"].dtype == np.uint8 and frame.images["front"].mean() > frame.images["back"].mean()
    rays = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(apply_lean_correction(rays, "real_levelled"), rays)
    with pytest.raises(ValueError):
        apply_lean_correction(rays, "unknown")
