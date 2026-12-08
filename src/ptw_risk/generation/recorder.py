"""
recorder.py

Logs every actor at every tick (no radius limit), the ego controls and IMU, and the
collision-sensor events, in the raw format of `ptw_risk.common.raw_format` (CARLA-native
units: metres, degrees, left-handed). Also starts / stops the CARLA recorder log used by
pass 2.

Actor objects only need the CARLA actor interface (`id`, `type_id`, `attributes`,
`get_transform()`, `get_velocity()`, `get_acceleration()`, `get_angular_velocity()`,
`bounding_box`), so serialization is testable with simple fakes.

Inputs : CARLA actors / sensor events, tick index, simulation time
Outputs: raw dicts; frames.jsonl.gz, events.json, collisions.jsonl, scene_meta.json
Used by: generation/pass1_simulate.py, generation/pass2_render.py
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ptw_risk.common import raw_format as rf
from ptw_risk.common.io.json_io import write_json
from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


def vec3(v: Any) -> list[float]:
    """[x, y, z] of a carla.Vector3D / Location (or any object with x, y, z)."""
    return [float(v.x), float(v.y), float(v.z)]


def rot3(r: Any) -> list[float]:
    """[pitch, yaw, roll] in degrees of a carla.Rotation."""
    return [float(r.pitch), float(r.yaw), float(r.roll)]


def actor_role(actor: Any, role_names: dict[str, str]) -> str:
    """
    Raw role of an actor from its `role_name` attribute (configs/carla/traffic.yaml).

    Walkers without a known role_name are "walker", other actors "background".
    """
    role_name = actor.attributes.get("role_name", "") if hasattr(actor, "attributes") else ""
    if role_name in role_names:
        return role_names[role_name]
    return "walker" if actor.type_id.startswith("walker.") else "background"


def actor_to_raw(actor: Any, role: str) -> dict[str, Any]:
    """
    Serialize one actor at the current tick (raw actor object, CARLA-native).

    Args:
        actor: CARLA vehicle or walker.
        role:  one of common.raw_format.ACTOR_ROLES.

    Returns:
        dict with keys common.raw_format.RAW_ACTOR_KEYS.
    """
    transform = actor.get_transform()
    return {
        "id": int(actor.id), "type_id": actor.type_id, "role": role,
        "loc": vec3(transform.location), "rot": rot3(transform.rotation),
        "vel": vec3(actor.get_velocity()), "acc": vec3(actor.get_acceleration()),
        "ang_vel": vec3(actor.get_angular_velocity()),
        "extent": vec3(actor.bounding_box.extent), "bbox_loc": vec3(actor.bounding_box.location),
    }


def ego_to_raw(ego_id: int, control: Any, imu: Optional[dict[str, list[float]]],
               lean_rad: float) -> dict[str, Any]:
    """
    Ego block of a raw frame.

    Args:
        ego_id:   CARLA id of the ego actor.
        control:  carla.VehicleControl (throttle, steer, brake).
        imu:      {"acc": [3], "gyro": [3]} from the IMU sensor (CARLA-native), or None.
        lean_rad: kinematic lean (generation/lean_pose.py), radians, positive = left.
                  Extra key beyond the raw contract; export may ignore it.
    """
    return {
        "actor_id": int(ego_id),
        "control": {"throttle": float(control.throttle), "steer": float(control.steer), "brake": float(control.brake)},
        "imu": imu if imu is not None else {"acc": [0.0, 0.0, 0.0], "gyro": [0.0, 0.0, 0.0]},
        "lean_rad": float(lean_rad),
    }


def frame_to_raw(frame: int, t_s: float, actors: list[dict[str, Any]], ego: dict[str, Any]) -> dict[str, Any]:
    """Assemble one raw frame object (keys: common.raw_format.RAW_FRAME_KEYS)."""
    return {"frame": int(frame), "t_s": float(t_s), "actors": actors, "ego": ego}


def imu_to_raw(imu_data: Any) -> dict[str, list[float]]:
    """carla.IMUMeasurement -> {"acc": [3] m/s^2, "gyro": [3] rad/s} (CARLA-native frame)."""
    return {"acc": vec3(imu_data.accelerometer), "gyro": vec3(imu_data.gyroscope)}


def collision_to_raw(event: Any, frame: int, t_s: float) -> dict[str, Any]:
    """carla.CollisionEvent -> raw collision object (see common/raw_format.py)."""
    other = event.other_actor
    return {"frame": int(frame), "t_s": float(t_s), "actor_id": int(event.actor.id),
            "other_id": int(other.id) if other is not None else -1, "impulse": vec3(event.normal_impulse)}


@dataclass
class SceneWriter:
    """
    Streams raw frames of one scene to disk and collects events and collisions.

    Attributes:
        scene_dir:  <raw_root>/<scene_name>.
        events:     raw event objects (scenario triggers, collisions).
        collisions: raw collision objects.
    """

    scene_dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    collisions: list[dict[str, Any]] = field(default_factory=list)
    _handle: Any = None

    def open(self) -> None:
        """Create the scene folder and open frames.jsonl.gz for writing."""
        self.scene_dir.mkdir(parents=True, exist_ok=True)
        self._handle = gzip.open(self.scene_dir / rf.FRAMES_FILE, "wt", encoding="utf-8")

    def write_frame(self, raw_frame: dict[str, Any]) -> None:
        """Append one raw frame (one JSON line)."""
        self._handle.write(json.dumps(raw_frame) + "\n")

    def close(self, scene_meta: dict[str, Any]) -> None:
        """Close the frame stream and write scene_meta.json, events.json, collisions.jsonl."""
        if self._handle is not None:
            self._handle.close()
        write_scene_meta(scene_meta, self.scene_dir)
        write_json(self.events, self.scene_dir / rf.EVENTS_FILE)
        write_collisions(self.collisions, self.scene_dir)


def write_scene_meta(scene_meta: dict[str, Any], scene_dir: Path) -> None:
    """Write scene_meta.json after checking that every contract key is present."""
    missing = [key for key in rf.RAW_SCENE_META_KEYS if key not in scene_meta]
    if missing:
        raise KeyError(f"scene_meta is missing keys {missing}")
    write_json(scene_meta, scene_dir / rf.SCENE_META_FILE)


def write_collisions(collisions: list[dict[str, Any]], scene_dir: Path) -> None:
    """Write collisions.jsonl (one object per line; empty file when there were none)."""
    with open(scene_dir / rf.COLLISIONS_FILE, "w", encoding="utf-8") as handle:
        for row in collisions:
            handle.write(json.dumps(row) + "\n")


def start_carla_recorder(client: Any, scene_dir: Path) -> Path:
    """Start the CARLA recorder (actor states for replay); returns the log path."""
    log_path = (scene_dir / rf.RECORDER_FILE).resolve()
    # The server writes the file; an absolute path keeps it out of the server's default folder.
    client.start_recorder(str(log_path), True)
    log.info("CARLA recorder started: %s", log_path)
    return log_path


def stop_carla_recorder(client: Any) -> None:
    """Stop the CARLA recorder."""
    client.stop_recorder()
