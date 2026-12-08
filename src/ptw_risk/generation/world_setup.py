"""
world_setup.py

Connects to the CARLA server, loads a town without map-placed parked vehicles, switches
to synchronous mode with a fixed time step, configures the traffic manager and sets the
weather (spec §5.2).

Inputs : WorldConfig, town name, weather preset name, seed
Outputs: (client, world, traffic manager) handles; settings restored on teardown
Used by: generation/pass1_simulate.py, generation/pass2_render.py
"""
from __future__ import annotations

from typing import Any

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import WorldConfig

log = get_logger(__name__)


def connect_client(cfg: WorldConfig) -> Any:
    """Connect to the CARLA server and warn when the server version differs from the config."""
    import carla

    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(cfg.timeout_s)
    server_version = client.get_server_version()
    if not server_version.startswith(cfg.carla_version):
        log.warning("CARLA server %s differs from configured %s", server_version, cfg.carla_version)
    return client


def load_town(client: Any, town: str, cfg: WorldConfig) -> Any:
    """
    Load a town; without the ParkedVehicles layer when configured.

    Map-placed parked cars have no actor ids and would appear unannotated in images
    (spec §22: checked by the audit identity check).
    """
    import carla

    layers = carla.MapLayer.All
    if cfg.disable_parked_vehicles:
        layers = carla.MapLayer.All ^ carla.MapLayer.ParkedVehicles
    world = client.load_world(town, map_layers=layers)
    if cfg.disable_parked_vehicles:
        disable_environment_vehicles(world)
    return world


def disable_environment_vehicles(world: Any) -> None:
    """Hide environment objects that look like vehicles (static parked cars in some towns)."""
    import carla

    labels = [carla.CityObjectLabel.Car, carla.CityObjectLabel.Truck, carla.CityObjectLabel.Bus,
              carla.CityObjectLabel.Motorcycle, carla.CityObjectLabel.Bicycle]
    ids = {obj.id for label in labels for obj in world.get_environment_objects(label)}
    world.enable_environment_objects(ids, False)
    log.info("disabled %d map-placed vehicle objects", len(ids))


def apply_sync_settings(world: Any, cfg: WorldConfig) -> Any:
    """Enable synchronous mode with `fixed_delta_seconds`; returns the previous settings."""
    previous = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = cfg.sync_mode
    settings.fixed_delta_seconds = cfg.fixed_delta_seconds
    world.apply_settings(settings)
    return previous


def setup_traffic_manager(client: Any, cfg: WorldConfig, seed: int) -> Any:
    """Traffic manager in synchronous mode with a fixed seed (deterministic background traffic)."""
    traffic_manager = client.get_trafficmanager(cfg.tm_port)
    traffic_manager.set_synchronous_mode(cfg.sync_mode)
    traffic_manager.set_random_device_seed(seed)
    return traffic_manager


def set_weather(world: Any, preset: str) -> None:
    """Apply a carla.WeatherParameters preset by name (e.g. "ClearNoon")."""
    import carla

    world.set_weather(getattr(carla.WeatherParameters, preset))


def setup_world(cfg: WorldConfig, town: str, weather: str, seed: int) -> tuple[Any, Any, Any, Any]:
    """
    Connect, load the town, set synchronous mode, traffic manager and weather.

    Returns:
        (client, world, traffic_manager, previous_settings).
    """
    client = connect_client(cfg)
    world = load_town(client, town, cfg)
    previous = apply_sync_settings(world, cfg)
    traffic_manager = setup_traffic_manager(client, cfg, seed)
    set_weather(world, weather)
    world.set_pedestrians_seed(seed)
    world.tick()
    return client, world, traffic_manager, previous


def restore_settings(world: Any, traffic_manager: Any, previous_settings: Any) -> None:
    """Put the server back into asynchronous mode so the next client starts clean."""
    traffic_manager.set_synchronous_mode(False)
    world.apply_settings(previous_settings)
