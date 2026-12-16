"""format_views.py: CARLA view paths and rig, nuScenes rescaling, map validity."""
from pathlib import Path

import numpy as np
import torch

from ptw_risk.common.geometry.rotations import matrix_to_quaternion
from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY
from ptw_risk.perception.camera_models import CameraModel, project, resized_camera
from ptw_risk.perception.config_schema import load_qwen_drive_config
from ptw_risk.perception.format_views import (make_carla_view_provider, make_nuscenes_view_provider,
                                              map_labels_with_validity, model_input_size)
from tests.perception.helpers import FakeView

LAYOUT = load_qwen_drive_config().data
MAX_PIXELS = load_qwen_drive_config().processor_max_pixels


def test_map_validity_bits():
    labels = np.array([[0, 3], [5, 3]])
    bits = np.full((2, 2), 0b100111, np.uint8)  # class 3 (crosswalk) invalid
    assert map_labels_with_validity(labels, bits, -1).tolist() == [[0, -1], [5, -1]]


def test_carla_provider_paths_and_rig():
    view = FakeView("equirect", 0.0, 0.0, 2 * np.pi, 2346, 1173)
    view.view, view.view_tag, view.format_name = "panorama", "<PANORAMA VIEW>", "equirect"
    tables = {"sample_data": {"sd": {"sample_token": "t", "channel": "CUBE_F", "calibrated_sensor_token": "c",
                                     "filename": "samples/CUBE_F/s01__CUBE_F__000003.jpg"}},
              "calibrated_sensor": {"c": {"translation": [0.1, 0.0, 1.3]}}}
    views = make_carla_view_provider(tables, [view], Path("/data"), LAYOUT, MAX_PIXELS)("t")
    assert views[0].image_path == Path("/data/formats/equirect/budget/IMG_PANORAMA/s01__CUBE_F__000003.jpg")
    assert torch.allclose(views[0].camera.ego_from_cambody[:3, 3], torch.tensor([0.1, 0.0, 1.3]))
    # The processor snaps 2346 x 1173 to whole 32 px merge blocks under the raised pixel cap.
    assert (views[0].camera.width_px, views[0].camera.height_px) == (2336, 1152)


def test_model_input_size_matches_processor_grid():
    assert model_input_size(896, 512, MAX_PIXELS) == (896, 512)
    assert model_input_size(1106, 622, MAX_PIXELS) == (1120, 608)
    assert model_input_size(830, 830, MAX_PIXELS) == (832, 832)
    assert model_input_size(2346, 1173, 1638400) == (1792, 896)  # official cap


def test_resized_pinhole_camera_keeps_angles():
    K = torch.tensor([[400.0, 0, 415.0], [0, 400.0, 415.0], [0, 0, 1]])
    cam = CameraModel("pinhole", torch.eye(4), 830, 830, K)
    small = resized_camera(cam, 832, 832)
    point = torch.tensor([[10.0, 2.0, 1.0]])
    u0, v0, _, _ = project(point, cam)
    u1, v1, _, _ = project(point, small)
    assert torch.allclose(u1 / 832, u0 / 830) and torch.allclose(v1 / 832, v0 / 830)


def test_nuscenes_provider_rescales_intrinsics():
    K = np.array([[1266.0, 0, 816.0], [0, 1266.0, 491.0], [0, 0, 1]])
    rot_opt = matrix_to_quaternion(np.eye(3) @ R_OPTICAL_FROM_BODY.T)  # camera looking forward
    tables = {"sample_data": {f"sd{c}": {"sample_token": "t", "channel": c, "calibrated_sensor_token": "c",
                                         "filename": f"samples/{c}/x.jpg", "width": 1600, "height": 900}
                              for c in LAYOUT.nuscenes_view_tags},
              "calibrated_sensor": {"c": {"translation": [1.5, 0.0, 1.5], "rotation": rot_opt.tolist(),
                                          "camera_intrinsic": K.tolist()}}}
    views = make_nuscenes_view_provider(tables, Path("/nusc"), LAYOUT, (896, 512))("t")
    cam = views[0].camera
    assert cam.width_px == 896 and np.isclose(float(cam.K[0, 0]), 1266.0 * 896 / 1600)
    u, v, depth, valid = project(torch.tensor([[11.5, 0.0, 1.5]]), cam)
    assert valid[0] and np.isclose(float(u[0]), 816.0 * 896 / 1600, atol=1e-3) and np.isclose(float(depth[0]), 10.0)
