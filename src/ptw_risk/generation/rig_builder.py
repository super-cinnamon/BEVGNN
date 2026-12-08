"""
rig_builder.py

Builds camera blueprints and relative transforms from configs/carla/rigs.yaml (spec §5.2):
the dash360 cube (6 x 90 deg faces, RGB + instance segmentation) at the per-scene ego
mount, and the optional bike_dash rig. Manual exposure; bloom, depth of field and motion
blur off. No LiDAR.

Inputs : RigsConfig, ego mount (CARLA convention, from ego_spawner)
Outputs: CameraSpec list (pure); spawned CARLA sensors
Used by: generation/pass2_render.py, generation/pass1_simulate.py (single-pass mode)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import RigConfig, RigsConfig
from ptw_risk.generation.ego_spawner import EgoMount

log = get_logger(__name__)

SENSOR_BLUEPRINTS = {"rgb": "sensor.camera.rgb", "instance": "sensor.camera.instance_segmentation"}


@dataclass(frozen=True)
class CameraSpec:
    """
    One camera to spawn, relative to the ego actor (CARLA convention).

    Attributes:
        channel:      output channel, e.g. "CUBE_F" (RGB in images/<channel>/, instance in inst/<channel>/).
        sensor_type:  "rgb" or "instance".
        location_m:   (x, y, z) relative to the ego actor, metres, CARLA axes.
        rotation_deg: (pitch, yaw, roll), degrees, CARLA convention.
        fov_deg, width_px, height_px: camera intrinsics.
    """

    channel: str
    sensor_type: str
    location_m: tuple[float, float, float]
    rotation_deg: tuple[float, float, float]
    fov_deg: float
    width_px: int
    height_px: int


def rig_origin(rig: RigConfig, mount: EgoMount) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """
    Location and base rotation of a rig: the jittered ego mount for dash360, fixed otherwise.

    Returns:
        ((x, y, z) metres, (pitch, yaw, roll) degrees), CARLA convention.
    """
    if rig.mount == "dash360_mount":
        return (mount.x_m, mount.y_m, mount.z_m), (mount.pitch_deg, mount.yaw_deg, mount.roll_deg)
    x, y, z = rig.fixed_location_m
    return (x, y, z), (0.0, 0.0, 0.0)


def rig_camera_specs(rig: RigConfig, mount: EgoMount) -> list[CameraSpec]:
    """
    Every camera of one rig (one per face per sensor type).

    The jitter rotation is added to each face's angles; for the small jitter used
    (a few degrees) adding Euler angles is an adequate approximation.
    """
    location, base = rig_origin(rig, mount)
    specs = []
    for face in rig.faces.values():
        rotation = (face.pitch_deg + base[0], face.yaw_deg + base[1], face.roll_deg + base[2])
        for sensor_type in rig.sensor_types:
            specs.append(CameraSpec(face.channel, sensor_type, location, rotation,
                                    rig.fov_deg, rig.width_px, rig.height_px))
    return specs


def all_camera_specs(cfg: RigsConfig, mount: EgoMount) -> list[CameraSpec]:
    """Camera specs of every enabled rig."""
    return [spec for name in cfg.enabled for spec in rig_camera_specs(cfg.rigs[name], mount)]


def camera_blueprint(blueprint_library: Any, spec: CameraSpec, cfg: RigsConfig) -> Any:
    """Configured CARLA camera blueprint for one CameraSpec."""
    blueprint = blueprint_library.find(SENSOR_BLUEPRINTS[spec.sensor_type])
    blueprint.set_attribute("image_size_x", str(spec.width_px))
    blueprint.set_attribute("image_size_y", str(spec.height_px))
    blueprint.set_attribute("fov", str(spec.fov_deg))
    if spec.sensor_type == "rgb":
        apply_attributes(blueprint, cfg.rgb_attributes)
    return blueprint


def apply_attributes(blueprint: Any, attributes: dict[str, str]) -> None:
    """Set every attribute the blueprint has; log (do not fail on) unknown ones."""
    for name, value in attributes.items():
        if blueprint.has_attribute(name):
            blueprint.set_attribute(name, value)
        else:
            log.warning("camera blueprint has no attribute %r (CARLA version?)", name)


def spec_transform(spec: CameraSpec) -> Any:
    """carla.Transform of a CameraSpec relative to its parent."""
    import carla

    return carla.Transform(carla.Location(*spec.location_m),
                           carla.Rotation(pitch=spec.rotation_deg[0], yaw=spec.rotation_deg[1], roll=spec.rotation_deg[2]))


def spawn_cameras(world: Any, specs: list[CameraSpec], cfg: RigsConfig,
                  parent: Any | None) -> dict[tuple[str, str], Any]:
    """
    Spawn cameras; attached to `parent` (option B) or free in the world (option A', posed each tick).

    Returns:
        dict (channel, sensor_type) -> carla sensor actor.
    """
    library = world.get_blueprint_library()
    sensors = {}
    for spec in specs:
        blueprint = camera_blueprint(library, spec, cfg)
        if parent is not None:
            actor = world.spawn_actor(blueprint, spec_transform(spec), attach_to=parent)
        else:
            actor = world.spawn_actor(blueprint, spec_transform(spec))
        sensors[(spec.channel, spec.sensor_type)] = actor
    return sensors
