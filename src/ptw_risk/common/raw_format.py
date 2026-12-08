"""
raw_format.py

The per-scene raw output of `generation/` and input of `export/` (spec §5, §6). Everything
in the raw folder is in CARLA's native left-handed convention (metres, degrees); export
converts with common/geometry/carla_frames.py.

Layout of <paths.raw_root>/<scene_name>/:

    scene_meta.json      SceneMeta fields (see RAW_SCENE_META_KEYS)
    frames.jsonl.gz      one JSON object per simulator tick (see RAW_FRAME_KEYS / RAW_ACTOR_KEYS)
    events.json          list of {type, frame, t_s, participants: [actor ids], source}
    collisions.jsonl     one object per collision-sensor event:
                         {frame, t_s, actor_id, other_id, impulse: [x, y, z]}
    recorder.log         CARLA recorder log (pass 1), kept for re-rendering
    images/<CHANNEL>/<frame:06d>.jpg   RGB per cube face (pass 2)
    inst/<CHANNEL>/<frame:06d>.png     instance segmentation (R = tag, G + 256 B = id)

Cube channels: CUBE_F, CUBE_R, CUBE_B, CUBE_L, CUBE_U, CUBE_D (dash360 rig).

Frame object keys:
    frame (int), t_s (float, simulation seconds since scene start),
    actors: list of actor objects (ALL actors, no radius limit, ego included),
    ego: {actor_id, control: {throttle, steer, brake}, imu: {acc: [3], gyro: [3]}}

Actor object keys:
    id (int), type_id (blueprint id), role ("ego" | "scenario" | "background" | "parked" | "walker"),
    loc [x, y, z] (bounding-box *ground* reference: CARLA actor location), rot [pitch, yaw, roll] deg,
    vel [3] m/s, acc [3] m/s^2, ang_vel [3] deg/s,
    extent [3] half-sizes of the CARLA bounding box (x along heading), bbox_loc [3] box-centre
    offset in the actor frame.

Inputs : none
Outputs: constants
Used by: generation/, export/, audit/
"""
from __future__ import annotations

SCENE_META_FILE = "scene_meta.json"
FRAMES_FILE = "frames.jsonl.gz"
EVENTS_FILE = "events.json"
COLLISIONS_FILE = "collisions.jsonl"
RECORDER_FILE = "recorder.log"
IMAGES_DIR = "images"
INSTANCE_DIR = "inst"

CUBE_FACES = ("F", "R", "B", "L", "U", "D")
CUBE_CHANNELS = tuple(f"CUBE_{face}" for face in CUBE_FACES)

RAW_SCENE_META_KEYS = (
    "scene_name", "town", "weather", "time_of_day", "traffic_density", "seed", "scenario_type",
    "carla_version", "generator_commit", "fixed_delta_seconds", "two_pass",
    "ego",          # {actor_id, blueprint, mount: {x, y, z, pitch, yaw, roll}} CARLA, relative to ego actor
    "rig",          # {name, face_size_px, faces: {F: {pitch, yaw, roll}, ...}}
    "crash_frame",  # first collision frame or null
)
RAW_FRAME_KEYS = ("frame", "t_s", "actors", "ego")
RAW_ACTOR_KEYS = ("id", "type_id", "role", "loc", "rot", "vel", "acc", "ang_vel", "extent", "bbox_loc")
ACTOR_ROLES = ("ego", "scenario", "background", "parked", "walker")


def frame_file_name(frame: int, suffix: str) -> str:
    """File name of one frame's image or mask, e.g. frame_file_name(12, '.jpg') -> '000012.jpg'."""
    return f"{frame:06d}{suffix}"
