"""
Synthetic raw scene (common/raw_format.py layout, CARLA left-handed) for export / audit tests.

World (CARLA coordinates, y to the right):
- ego motorcycle (id 100) drives along +x at 5 m/s, y = 21.75 (right driving lane);
- car (id 200) at y = 17.0, i.e. 4.75 m to the ego's LEFT, moving +x at 3 m/s;
- walker (id 300) at x = 20, y = 25 - 1.5 t: moving towards the ego's left at 1.5 m/s,
  with the CARLA velocity reported as zero (the AI-walker bug);
- a traffic cone (id 400) that is not an agent.
Map (OpenDRIVE, y up = -CARLA y): straight road along x at y_odr = -20, lane 1 / -1
driving (3.5 m), lane 2 / -2 sidewalk (2 m), marked centre line, one crosswalk at s = 25.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ptw_risk.common.io.image_io import write_image
from ptw_risk.common.io.json_io import write_json, write_jsonl
from ptw_risk.common.io.mask_io import write_instance_png
from ptw_risk.common.raw_format import frame_file_name

N_FRAMES = 12
DT_S = 0.1
FACE_PX = 8
EGO_ID, CAR_ID, WALKER_ID, CONE_ID = 100, 200, 300, 400
RIDER_TAG, MOTO_TAG, CAR_TAG, PED_TAG = 13, 18, 14, 12
FACES = {"F": (0, 0, 0), "R": (0, 90, 0), "B": (0, 180, 0), "L": (0, -90, 0), "U": (90, 0, 0), "D": (-90, 0, 0)}

XODR = """<?xml version="1.0"?>
<OpenDRIVE>
  <road id="7" length="100.0" junction="-1">
    <planView><geometry s="0" x="0" y="-20" hdg="0" length="100"><line/></geometry></planView>
    <lanes>
      <laneSection s="0">
        <left>
          <lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/><roadMark type="none"/></lane>
          <lane id="2" type="sidewalk"><width sOffset="0" a="2.0" b="0" c="0" d="0"/></lane>
        </left>
        <center><lane id="0" type="none"><roadMark type="solid"/></lane></center>
        <right>
          <lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/><roadMark type="none"/></lane>
          <lane id="-2" type="sidewalk"><width sOffset="0" a="2.0" b="0" c="0" d="0"/></lane>
        </right>
      </laneSection>
    </lanes>
    <objects>
      <object type="crosswalk" id="1" s="25" t="0" hdg="0">
        <outline>
          <cornerLocal u="-1.5" v="-3.5" z="0"/><cornerLocal u="1.5" v="-3.5" z="0"/>
          <cornerLocal u="1.5" v="3.5" z="0"/><cornerLocal u="-1.5" v="3.5" z="0"/>
        </outline>
      </object>
    </objects>
  </road>
</OpenDRIVE>
"""


def actor(aid: int, type_id: str, role: str, loc: list, vel: list, extent: list) -> dict:
    """Raw actor record (CARLA convention)."""
    return {"id": aid, "type_id": type_id, "role": role, "loc": loc, "rot": [0.0, 0.0, 0.0], "vel": vel,
            "acc": [0.0, 0.0, 0.0], "ang_vel": [0.0, 0.0, 0.0], "extent": extent, "bbox_loc": [0.0, 0.0, extent[2]]}


def frame_record(frame: int) -> dict:
    """One raw frame."""
    t = frame * DT_S
    actors = [
        actor(EGO_ID, "vehicle.yamaha.yzf", "ego", [10 + 5 * t, 21.75, 0.0], [5.0, 0.0, 0.0], [1.1, 0.4, 0.7]),
        actor(CAR_ID, "vehicle.audi.tt", "background", [30 + 3 * t, 17.0, 0.0], [3.0, 0.0, 0.0], [2.0, 0.9, 0.7]),
        actor(WALKER_ID, "walker.pedestrian.0001", "walker", [20.0, 25 - 1.5 * t, 0.0], [0.0, 0.0, 0.0],
              [0.3, 0.3, 0.9]),
        actor(CONE_ID, "static.prop.cone", "parked", [5.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.2, 0.3]),
    ]
    return {"frame": frame, "t_s": t, "actors": actors,
            "ego": {"actor_id": EGO_ID, "control": {"throttle": 0.3, "steer": 0.0, "brake": 0.0},
                    "imu": {"acc": [0.0, 0.0, 9.81], "gyro": [0.0, 0.0, 0.0]}}}


def scene_meta(name: str, town: str, weather: str) -> dict:
    """scene_meta.json content."""
    return {"scene_name": name, "town": town, "weather": weather, "time_of_day": "noon", "traffic_density": "low",
            "seed": 42, "scenario_type": "cut_in", "carla_version": "0.9.15", "generator_commit": "abc123",
            "fixed_delta_seconds": DT_S, "two_pass": True, "crash_frame": 8,
            "ego": {"actor_id": EGO_ID, "blueprint": "vehicle.yamaha.yzf",
                    "mount": {"x": 0.0, "y": 0.0, "z": 1.4, "pitch": 0.0, "yaw": 0.0, "roll": 0.0}},
            "rig": {"name": "dash360", "face_size_px": FACE_PX,
                    "faces": {k: {"pitch": p, "yaw": y, "roll": r} for k, (p, y, r) in FACES.items()}}}


def face_instance(face: str) -> tuple[np.ndarray, np.ndarray]:
    """Instance image of a face: ego on D (rider on top half), car on L, walker on R."""
    tags = np.zeros((FACE_PX, FACE_PX), np.uint8)
    ids = np.zeros((FACE_PX, FACE_PX), np.int64)
    if face == "D":
        ids[:, 2:6], tags[:4, 2:6], tags[4:, 2:6] = EGO_ID, RIDER_TAG, MOTO_TAG
    if face == "L":
        ids[3:6, 1:7], tags[3:6, 1:7] = CAR_ID, CAR_TAG
    if face == "R":
        ids[2:7, 3:5], tags[2:7, 3:5] = WALKER_ID, PED_TAG
    return tags, ids


def write_images(scene_dir: Path) -> None:
    """RGB and instance files of every face and frame."""
    rgb = np.full((FACE_PX, FACE_PX, 3), 128, np.uint8)
    for frame in range(N_FRAMES):
        for face in FACES:
            write_image(rgb, scene_dir / "images" / f"CUBE_{face}" / frame_file_name(frame, ".jpg"))
            write_instance_png(*face_instance(face), scene_dir / "inst" / f"CUBE_{face}" / frame_file_name(frame, ".png"))


def make_raw_scene(raw_root: Path, name: str = "scene_0001", town: str = "Town03", weather: str = "ClearNoon") -> Path:
    """Write a complete synthetic raw scene and return its folder."""
    scene_dir = Path(raw_root) / name
    write_json(scene_meta(name, town, weather), scene_dir / "scene_meta.json")
    write_jsonl([frame_record(f) for f in range(N_FRAMES)], scene_dir / "frames.jsonl.gz")
    write_json([{"type": "trigger_cut_in", "frame": 5, "t_s": 0.5, "participants": [CAR_ID], "source": "script"}],
               scene_dir / "events.json")
    write_jsonl([{"frame": 8, "t_s": 0.8, "actor_id": EGO_ID, "other_id": CAR_ID, "impulse": [1.0, 0.0, 0.0]}],
                scene_dir / "collisions.jsonl")
    (scene_dir / "recorder.log").write_bytes(b"log")
    (scene_dir / "map.xodr").write_text(XODR)
    write_images(scene_dir)
    return scene_dir
