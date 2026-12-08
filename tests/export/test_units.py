"""Unit tests of small export helpers with hand-computed values."""
import numpy as np

from ptw_risk.common.dataset_config import SplitsConfig
from ptw_risk.export.actor_conversion import convert_actor
from ptw_risk.export.config_schema import EgoMaskValues, load_export_config
from ptw_risk.export.ego_masks import ego_mask
from ptw_risk.export.ext_tables.ego_state import kinematic_lean_rad
from ptw_risk.export.mot_tracks import equirect_box
from ptw_risk.export.splits import assign_splits
from ptw_risk.export.visibility import face_visibility
from tests.export.synthetic_raw import actor


def test_convert_actor_box_centre_and_yaw():
    raw = actor(1, "vehicle.audi.tt", "background", [1.0, 2.0, 0.0], [0.0, 3.0, 0.0], [2.0, 1.0, 0.75])
    raw["rot"] = [0.0, 90.0, 0.0]  # CARLA yaw +90: facing CARLA +y (to the right)
    raw["bbox_loc"] = [0.5, 0.0, 0.75]  # box centre 0.5 m ahead of the actor origin
    state = convert_actor(raw)
    assert np.isclose(state.yaw_rad, -np.pi / 2)
    assert np.allclose(state.center_m, [1.0, -2.5, 0.75])  # ahead = -y in our frame
    assert np.allclose(state.vel_mps, [0.0, -3.0, 0.0]) and np.allclose(state.size_wlh_m, [2.0, 4.0, 1.5])


def test_ego_mask_values():
    tags = np.array([[13, 18], [14, 13]], np.uint8)
    ids = np.array([[5, 5], [7, 7]])
    mask = ego_mask(tags, ids, 5, 13, EgoMaskValues(0, 1, 2))
    assert mask.tolist() == [[2, 1], [0, 0]]


def test_face_visibility():
    ids = np.zeros((4, 4), int)
    ids[1:3, 0:3] = 9
    hits = face_visibility(ids, {9, 11})
    assert len(hits) == 1 and hits[0][1] == 6 and hits[0][2].tolist() == [0, 1, 3, 3]


def test_equirect_box_seam():
    cfg = load_export_config().mot
    # A small box straight behind the rig straddles the seam: u1 just below W, u2 just above.
    corners = np.array([[-10.0, y, z] for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    box = equirect_box(corners, cfg)
    assert box[0] < cfg.width_px < box[2] and box[2] - box[0] < 0.05 * cfg.width_px
    inside = np.array([[x, y, 0.0] for x in (-1, 1) for y in (-1, 1)])
    assert equirect_box(inside, cfg) is None  # camera inside the box


def test_splits():
    cfg = SplitsConfig(["Town10HD"], ["WetCloudyNight"], 0.5, 0)
    metas = [{"scene_name": f"s{i}", "town": "Town03", "weather": "ClearNoon"} for i in range(4)]
    metas += [{"scene_name": "t1", "town": "Town10HD", "weather": "ClearNoon"},
              {"scene_name": "t2", "town": "Town03", "weather": "WetCloudyNight"}]
    splits = assign_splits(metas, cfg)
    assert splits["t1"] == splits["t2"] == "test"
    assert sorted(v for k, v in splits.items() if k.startswith("s")) == ["train", "train", "val", "val"]


def test_kinematic_lean():
    # v = 10 m/s, yaw rate 0.981 rad/s -> lateral acc = g -> 45 deg.
    assert np.isclose(kinematic_lean_rad(np.array([10.0]), np.array([0.981]), 9.81)[0], np.pi / 4)
