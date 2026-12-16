"""Tests of the nucarla raw import: rotations, actor records, scene meta, events."""
import numpy as np
import pytest

from ptw_risk.raw_import.carla_rotation import (carla_rotation_matrix_rh, rh_matrix_to_carla_rotation,
                                                world_offset_to_actor_frame)
from ptw_risk.raw_import.config_schema import load_raw_import_config
from ptw_risk.raw_import.nucarla_actors import convert_frame
from ptw_risk.raw_import.nucarla_events import convert_collision, convert_event, event_participants
from ptw_risk.raw_import.nucarla_meta import relative_face_rotation, town_name

MOUNT = {"x": 0.5, "y": 0.0, "z": 1.2, "pitch": 1.6, "yaw": 0.5, "roll": 0.0}


def test_rotation_round_trip():
    rot = rh_matrix_to_carla_rotation(carla_rotation_matrix_rh(10.0, -35.0, 4.0))
    assert rot == pytest.approx({"pitch": 10.0, "yaw": -35.0, "roll": 4.0})


def test_offset_of_actor_heading_minus_x():
    # CARLA yaw 180: the actor's forward axis is world -x, so a world offset of -1 m in x
    # is +1 m forward in the actor frame; CARLA y (right) flips as well.
    offset = world_offset_to_actor_frame([-1.0, 0.5, 0.2], [0.0, 180.0, 0.0])
    assert offset == pytest.approx([1.0, -0.5, 0.2], abs=1e-9)


def test_relative_face_rotation_removes_mount():
    # A camera built as mount @ (yaw 90) is recovered as yaw 90 relative to the mount.
    camera = carla_rotation_matrix_rh(MOUNT["pitch"], MOUNT["yaw"], 0.0) @ carla_rotation_matrix_rh(0.0, 90.0, 0.0)
    pyr = rh_matrix_to_carla_rotation(camera)
    face = relative_face_rotation(MOUNT, [pyr["pitch"], pyr["yaw"], pyr["roll"]])
    assert face == pytest.approx({"pitch": 0.0, "yaw": 90.0, "roll": 0.0}, abs=1e-6)


def test_convert_frame_puts_ego_first_and_maps_roles():
    cfg = load_raw_import_config()
    ego = {"id": 7, "type_id": "vehicle.yamaha.yzf", "location": [10.0, 5.0, 0.0], "rotation": [0.0, 0.0, 0.0],
           "bbox_center": [10.2, 5.0, 0.7], "extent": [1.0, 0.4, 0.7], "velocity": [1, 0, 0],
           "acceleration": [0, 0, 0], "angular_velocity": [0, 0, 0], "control": {"throttle": 0.5, "steer": 0, "brake": 0}}
    other = {"id": 9, "type_id": "vehicle.audi.a2", "role": "adversary", "center": [20.0, 5.0, 0.8],
             "rotation": [0.0, 90.0, 0.0], "extent": [2, 1, 0.8], "velocity": [0, 1, 0], "acceleration": [0, 0, 0],
             "angular_velocity": [0, 0, 0]}
    raw = convert_frame({"idx": 3, "t": 0.3, "ego": ego, "imu": None, "actors": [other]}, cfg)
    assert raw["frame"] == 3 and raw["t_s"] == 0.3 and "imu" not in raw["ego"]
    assert [a["role"] for a in raw["actors"]] == ["ego", "scenario"]
    assert raw["actors"][0]["bbox_loc"] == pytest.approx([0.2, 0.0, 0.7])
    assert raw["actors"][1]["loc"] == other["center"] and raw["actors"][1]["bbox_loc"] == [0.0, 0.0, 0.0]


def test_events_and_collisions():
    assert event_participants({"participants": [{"id": 71, "mode": "x"}, 72], "other_id": 5}) == [71, 72, 5]
    event = convert_event({"t": 1.5, "event": "crash", "other_id": 509}, fps=10.0, source="script")
    assert event == {"type": "crash", "frame": 15, "t_s": 1.5, "participants": [509], "source": "script"}
    collision = convert_collision({"frame": 210, "other_id": 509, "impulse": 3.0, "t": 16.5}, 45, 192)
    assert collision["frame"] == 165 and collision["actor_id"] == 192 and collision["impulse"] == [3.0, 0.0, 0.0]


def test_town_name():
    assert town_name("Town10HD_Opt") == "Town10HD" and town_name("Town03") == "Town03"
