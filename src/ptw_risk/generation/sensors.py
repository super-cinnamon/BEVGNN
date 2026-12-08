"""
sensors.py

Non-camera sensors of the ego (collision, IMU) and a small buffer that collects
asynchronous sensor callbacks so the synchronous main loop can read them per tick.

Inputs : CARLA world, ego actor
Outputs: SensorBuffer filled by callbacks; spawned sensor actors
Used by: generation/pass1_simulate.py, generation/pass2_render.py
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from ptw_risk.common.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class SensorBuffer:
    """Thread-safe store of sensor data keyed by name; callbacks append, the loop drains."""

    _items: dict[str, list[Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def push(self, name: str, item: Any) -> None:
        """Called from a sensor callback thread."""
        with self._lock:
            self._items.setdefault(name, []).append(item)

    def drain(self, name: str) -> list[Any]:
        """Return and clear every item received under `name`."""
        with self._lock:
            return self._items.pop(name, [])

    def latest(self, name: str) -> Any | None:
        """Most recent item under `name` (others are discarded), or None."""
        items = self.drain(name)
        return items[-1] if items else None


def attach_collision_sensor(world: Any, ego: Any, buffer: SensorBuffer) -> Any:
    """Collision sensor on the ego; events go to buffer['collision']."""
    import carla

    blueprint = world.get_blueprint_library().find("sensor.other.collision")
    sensor = world.spawn_actor(blueprint, carla.Transform(), attach_to=ego)
    sensor.listen(lambda event: buffer.push("collision", event))
    return sensor


def attach_imu(world: Any, ego: Any, buffer: SensorBuffer, sensor_tick_s: float) -> Any:
    """IMU sensor on the ego, sampling every tick; measurements go to buffer['imu']."""
    import carla

    blueprint = world.get_blueprint_library().find("sensor.other.imu")
    blueprint.set_attribute("sensor_tick", str(sensor_tick_s))
    sensor = world.spawn_actor(blueprint, carla.Transform(), attach_to=ego)
    sensor.listen(lambda data: buffer.push("imu", data))
    return sensor


@dataclass
class FrameQueue:
    """Per-camera queue of images; `wait_for(world_frame)` returns the image of that frame."""

    timeout_s: float
    _queue: "queue.Queue[Any]" = field(default_factory=queue.Queue)

    def put(self, image: Any) -> None:
        """Sensor callback."""
        self._queue.put(image)

    def wait_for(self, world_frame: int) -> Any:
        """Block until the image of `world_frame` arrives (older images are dropped)."""
        while True:
            image = self._queue.get(timeout=self.timeout_s)
            if image.frame == world_frame:
                return image
            if image.frame > world_frame:
                raise RuntimeError(f"camera skipped frame {world_frame} (got {image.frame})")


def listen_cameras(cameras: dict[tuple[str, str], Any], timeout_s: float) -> dict[tuple[str, str], FrameQueue]:
    """Attach a FrameQueue to every camera."""
    queues = {}
    for key, camera in cameras.items():
        queues[key] = FrameQueue(timeout_s)
        camera.listen(queues[key].put)
    return queues
