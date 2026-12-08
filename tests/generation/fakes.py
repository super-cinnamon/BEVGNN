"""Minimal stand-ins for CARLA objects (no simulator needed)."""
from types import SimpleNamespace


def vec(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def fake_actor(actor_id, type_id, loc=(0.0, 0.0, 0.0), yaw=0.0, vel=(0.0, 0.0, 0.0), role_name=""):
    transform = SimpleNamespace(location=vec(*loc), rotation=SimpleNamespace(pitch=0.0, yaw=yaw, roll=0.0))
    return SimpleNamespace(
        id=actor_id, type_id=type_id, attributes={"role_name": role_name} if role_name else {},
        get_transform=lambda: transform, get_velocity=lambda: vec(*vel), get_acceleration=lambda: vec(),
        get_angular_velocity=lambda: vec(0.0, 0.0, 5.0),
        bounding_box=SimpleNamespace(extent=vec(2.0, 0.9, 0.7), location=vec(0.0, 0.0, 0.7)),
    )
