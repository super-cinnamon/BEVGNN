"""End-to-end export of the synthetic raw scene (tests/export/synthetic_raw.py)."""
import numpy as np

from ptw_risk.common.io.mask_io import read_mask
from ptw_risk.common.io.mot_io import read_mot
from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.tokens import instance_token
from ptw_risk.export.ext_tables.ext_io import read_ext_table
from tests.export.synthetic_raw import CAR_ID, EGO_ID, N_FRAMES, WALKER_ID


def annotations_of(tables, actor_id):
    tok = instance_token("scene_0001", actor_id)
    return [a for a in tables["sample_annotation"] if a["instance_token"] == tok]


def test_frame_zero_dropped(exported):
    _, tables = exported
    frames = [s["frame"] for s in tables["sample"]]
    assert frames == list(range(1, N_FRAMES))
    assert [s["is_keyframe"] for s in tables["sample"]][:6] == [True, False, False, False, False, True]


def test_ego_excluded_but_has_two_instances(exported):
    _, tables = exported
    assert not annotations_of(tables, EGO_ID)
    ego = [i for i in tables["instance"] if i["is_ego"]]
    assert sorted(i["category_name"] for i in ego) == ["ego.motorcycle", "ego.rider"]
    assert all(i["nbr_annotations"] == 0 for i in ego)


def test_car_on_the_left_has_positive_relative_y(exported):
    _, tables = exported
    car = annotations_of(tables, CAR_ID)[0]
    ego = next(p for p in tables["ego_pose"] if p["timestamp"] == 100000)
    # Ego faces +x (yaw 0), so ego-frame y = global y difference: CARLA 17 vs 21.75 -> +4.75 m.
    assert np.isclose(car["translation"][1] - ego["translation"][1], 4.75)


def test_pedestrian_velocity_from_positions(exported):
    _, tables = exported
    ped = annotations_of(tables, WALKER_ID)
    vel = np.array([a["velocity"] for a in ped])
    # CARLA y decreases by 1.5 m/s -> right-handed y increases by 1.5 m/s (raw velocity was 0).
    assert np.allclose(vel, [[0.0, 1.5]] * len(ped))


def test_bev_raster_classes(exported):
    data_root, tables = exported
    raster = read_mask(data_root / f"maps/bev/{tables['sample'][0]['token']}.png")
    assert raster.shape == (400, 200)
    assert raster[200, 100] == 0  # cell under the ego: driveable
    present = set(np.unique(raster).tolist())
    assert {0, 1, 2, 3, 4, 5} <= present  # driveable, line, edge, crosswalk, walkway, background
    valid = read_mask(data_root / f"maps/bev_valid/{tables['sample'][0]['token']}.png")
    assert valid[0, 0] == 0b111111


def test_lane_table(exported):
    data_root, _ = exported
    lanes = read_ext_table(data_root, "lane")
    car = lanes[lanes.instance_token == instance_token("scene_0001", CAR_ID)].iloc[0]
    assert (car.road_id, car.lane_id, car.lane_type) == ("7", 1, "driving")


def test_masks_visibility_and_tracks(exported):
    data_root, tables = exported
    ego_mask = read_mask(data_root / "samples/EGO_D/scene_0001__EGO_D__000001.png")
    assert set(np.unique(ego_mask)) == {0, 1, 2}
    vis = read_ext_table(data_root, "visibility")
    car_vis = vis[vis.instance_token == instance_token("scene_0001", CAR_ID)]
    assert set(car_vis.face) == {"L"} and (car_vis.visible_px == 18).all()
    mot = read_mot(data_root / "tracks/gt/equirect/scene_0001.txt")
    assert set(mot.track_id) == {CAR_ID, WALKER_ID}
    # Car is ahead-left: centre between forward (u = W/2) and left (u = W/4).
    car_box = mot[mot.track_id == CAR_ID].iloc[0]
    assert 2346 / 4 < car_box.x + car_box.w / 2 < 2346 / 2


def test_other_tables(exported):
    data_root, tables = exported
    assert len(tables["sample_data"]) == 12 * (N_FRAMES - 1)
    assert read_json(data_root / "splits.json")["train"] == ["scene_0001"]
    assert read_json(data_root / "manifest.json")["scenes"]["scene_0001"]["seed"] == 42
    events = read_ext_table(data_root, "event")
    assert set(events.event_type) == {"trigger_cut_in", "collision"}
    assert (data_root / "logs/scene_0001.log").exists()
    assert len(read_ext_table(data_root, "imu")) == N_FRAMES
    agents = read_ext_table(data_root, "agent_state")
    assert set(agents.actor_id) == {EGO_ID, CAR_ID, WALKER_ID}  # cone is not an agent
