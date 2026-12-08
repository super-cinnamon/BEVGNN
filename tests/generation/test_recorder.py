"""Tests for recorder.py serialization and the scene writer."""
from types import SimpleNamespace

from ptw_risk.common import raw_format as rf
from ptw_risk.common.io.json_io import read_json, read_jsonl
from ptw_risk.generation.recorder import SceneWriter, actor_role, actor_to_raw, ego_to_raw, frame_to_raw
from tests.generation.fakes import fake_actor

ROLE_NAMES = {"hero": "ego", "parked": "parked"}


def test_actor_to_raw_has_contract_keys():
    actor = fake_actor(7, "vehicle.audi.tt", loc=(1.0, -2.0, 0.5), yaw=30.0, vel=(3.0, 0.0, 0.0))
    raw = actor_to_raw(actor, "background")
    assert tuple(raw) == rf.RAW_ACTOR_KEYS
    assert raw["loc"] == [1.0, -2.0, 0.5] and raw["rot"] == [0.0, 30.0, 0.0] and raw["extent"] == [2.0, 0.9, 0.7]


def test_roles():
    assert actor_role(fake_actor(1, "vehicle.x", role_name="hero"), ROLE_NAMES) == "ego"
    assert actor_role(fake_actor(2, "walker.pedestrian.0001"), ROLE_NAMES) == "walker"
    assert actor_role(fake_actor(3, "vehicle.x"), ROLE_NAMES) == "background"


def test_scene_writer_round_trip(tmp_path):
    writer = SceneWriter(tmp_path / "scene")
    writer.open()
    control = SimpleNamespace(throttle=0.5, steer=0.0, brake=0.0)
    ego = ego_to_raw(1, control, None, 0.1)
    writer.write_frame(frame_to_raw(1, 0.1, [actor_to_raw(fake_actor(1, "vehicle.yamaha.yzf"), "ego")], ego))
    writer.collisions.append({"frame": 1, "t_s": 0.1, "actor_id": 1, "other_id": 2, "impulse": [0, 0, 0]})
    meta = {key: None for key in rf.RAW_SCENE_META_KEYS}
    writer.close(meta)
    frames = read_jsonl(tmp_path / "scene" / rf.FRAMES_FILE)
    assert tuple(frames[0]) == rf.RAW_FRAME_KEYS and frames[0]["ego"]["control"]["throttle"] == 0.5
    assert read_json(tmp_path / "scene" / rf.EVENTS_FILE) == []
    assert read_jsonl(tmp_path / "scene" / rf.COLLISIONS_FILE)[0]["other_id"] == 2
