"""
traffic_spawner.py

Spawns background traffic (spec §5.2): autopilot vehicles (with a share of PTWs), AI
walkers, and parked vehicles that *we* spawn (so they have actor ids and annotations,
unlike map-placed parked cars). Counts come from configs/carla/traffic.yaml.

Inputs : TrafficConfig, density level, CARLA world / traffic manager, seeded generator
Outputs: lists of spawned actors (vehicles, walkers + controllers, parked)
Used by: generation/pass1_simulate.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ptw_risk.common.logging_utils import get_logger
from ptw_risk.generation.config_schema import DensityConfig, TrafficConfig

log = get_logger(__name__)

@dataclass
class TrafficActors:
    """Actors spawned for background traffic (destroyed at scene end)."""

    vehicles: list[Any] = field(default_factory=list)
    walkers: list[Any] = field(default_factory=list)
    walker_controllers: list[Any] = field(default_factory=list)
    parked: list[Any] = field(default_factory=list)

    def all_actors(self) -> list[Any]:
        """Every spawned actor, controllers first (they must be destroyed before walkers)."""
        return self.walker_controllers + self.walkers + self.vehicles + self.parked


def split_vehicle_counts(density: DensityConfig) -> tuple[int, int]:
    """
    (number of PTWs, number of other vehicles) for a density level.

    Example:
        50 vehicles, ptw_fraction 0.15 -> (8, 42) (rounded to nearest).
    """
    n_ptw = int(round(density.vehicles * density.ptw_fraction))
    return n_ptw, density.vehicles - n_ptw


def pick_blueprints(library: Any, pattern: str, rng: np.random.Generator, count: int,
                    four_wheels: bool | None = None) -> list[Any]:
    """`count` random blueprints matching `pattern`, optionally filtered by wheel count."""
    candidates = list(library.filter(pattern))
    if four_wheels is not None:
        candidates = [bp for bp in candidates
                      if bp.has_attribute("number_of_wheels")
                      and (int(bp.get_attribute("number_of_wheels")) == 4) == four_wheels]
    return [candidates[int(i)] for i in rng.integers(len(candidates), size=count)]


def spawn_vehicles(world: Any, traffic_manager: Any, density: DensityConfig, cfg: TrafficConfig,
                   rng: np.random.Generator) -> list[Any]:
    """Spawn autopilot vehicles at free spawn points (PTW share from `ptw_fraction`)."""
    library = world.get_blueprint_library()
    n_ptw, n_other = split_vehicle_counts(density)
    blueprints = (pick_blueprints(library, "vehicle.*", rng, n_ptw, four_wheels=False)
                  + pick_blueprints(library, "vehicle.*", rng, n_other, four_wheels=True))
    points = world.get_map().get_spawn_points()
    order = rng.permutation(len(points))
    vehicles = []
    for blueprint, index in zip(blueprints, order):
        blueprint.set_attribute("role_name", "background")
        vehicle = world.try_spawn_actor(blueprint, points[int(index)])
        if vehicle is not None:
            vehicle.set_autopilot(True, traffic_manager.get_port())
            vehicles.append(vehicle)
    configure_traffic_manager(traffic_manager, cfg)
    return vehicles


def configure_traffic_manager(traffic_manager: Any, cfg: TrafficConfig) -> None:
    """Global traffic-manager behaviour from the config."""
    traffic_manager.set_global_distance_to_leading_vehicle(cfg.global_distance_to_leading_m)
    traffic_manager.global_percentage_speed_difference(cfg.speed_difference_pct)


def spawn_walkers(world: Any, count: int, cfg: TrafficConfig, rng: np.random.Generator) -> tuple[list[Any], list[Any]]:
    """
    Spawn AI walkers at random navigation points and start their controllers.

    Returns:
        (walkers, controllers).
    """
    import carla

    library = world.get_blueprint_library()
    world.set_pedestrians_cross_factor(cfg.walker_cross_fraction)
    walkers, controllers = [], []
    for blueprint in pick_blueprints(library, "walker.pedestrian.*", rng, count):
        location = world.get_random_location_from_navigation()
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        walker = world.try_spawn_actor(blueprint, carla.Transform(location)) if location else None
        if walker is None:
            continue
        controller = world.spawn_actor(library.find("controller.ai.walker"), carla.Transform(), walker)
        walkers.append(walker)
        controllers.append(controller)
    world.tick()  # controllers need one tick before start()
    for controller in controllers:
        controller.start()
        controller.go_to_location(world.get_random_location_from_navigation())
        controller.set_max_speed(float(rng.uniform(*cfg.walker_speed_mps)))
    return walkers, controllers


def spawn_parked(world: Any, count: int, cfg: TrafficConfig, rng: np.random.Generator) -> list[Any]:
    """Spawn parked cars near the kerb (lane spawn point shifted right), physics off."""
    import carla

    library = world.get_blueprint_library()
    points = world.get_map().get_spawn_points()
    parked = []
    for blueprint, index in zip(pick_blueprints(library, "vehicle.*", rng, count, four_wheels=True),
                                rng.permutation(len(points))):
        blueprint.set_attribute("role_name", "parked")
        transform = points[int(index)]
        right = transform.get_right_vector()
        transform.location += carla.Location(x=right.x, y=right.y) * cfg.parked_lateral_offset_m
        vehicle = world.try_spawn_actor(blueprint, transform)
        if vehicle is not None:
            vehicle.set_simulate_physics(False)
            parked.append(vehicle)
    return parked


def spawn_traffic(world: Any, traffic_manager: Any, density_name: str, cfg: TrafficConfig,
                  rng: np.random.Generator) -> TrafficActors:
    """Spawn parked vehicles, moving vehicles and walkers for one density level."""
    density = cfg.densities[density_name]
    traffic = TrafficActors()
    traffic.parked = spawn_parked(world, density.parked, cfg, rng)
    traffic.vehicles = spawn_vehicles(world, traffic_manager, density, cfg, rng)
    traffic.walkers, traffic.walker_controllers = spawn_walkers(world, density.walkers, cfg, rng)
    log.info("traffic %s: %d vehicles, %d walkers, %d parked", density_name,
             len(traffic.vehicles), len(traffic.walkers), len(traffic.parked))
    return traffic


def destroy_actors(client: Any, actors: list[Any]) -> None:
    """Destroy actors in one batch (stops walker controllers first)."""
    import carla

    for actor in actors:
        if actor.type_id.startswith("controller."):
            actor.stop()
    client.apply_batch([carla.command.DestroyActor(actor) for actor in actors])
