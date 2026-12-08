"""Tests for scene_plan.py, ego_spawner.py (pure parts) and rig_builder.py camera specs."""
import pytest

from ptw_risk.common.dataset_config import load_splits
from ptw_risk.common.raw_format import RAW_SCENE_META_KEYS
from ptw_risk.common.seeding import make_rng
from ptw_risk.generation.config_schema import load_generation_config, load_scenario_config
from ptw_risk.generation.ego_spawner import choose_ego
from ptw_risk.generation.rig_builder import all_camera_specs
from ptw_risk.generation.scene_plan import SceneRequest, build_scene_meta, plan_scene, towns_for_split


@pytest.fixture(scope="module")
def cfg():
    return load_generation_config()


def test_plan_is_deterministic_and_respects_split(cfg):
    request = SceneRequest("cut_in_test_000001", "cut_in", "test", 1)
    plan_a = plan_scene(request, cfg, load_scenario_config("cut_in"), load_splits())
    plan_b = plan_scene(request, cfg, load_scenario_config("cut_in"), load_splits())
    assert plan_a == plan_b
    assert plan_a.town in load_splits().held_out_towns
    assert plan_a.weather in cfg.weather.presets["test"]


def test_train_towns_exclude_held_out(cfg):
    towns = towns_for_split("train", cfg.world.towns, load_splits())
    assert towns and not set(towns) & set(load_splits().held_out_towns)
    with pytest.raises(ValueError):
        towns_for_split("bad", cfg.world.towns, load_splits())


def test_mount_jitter_within_bounds(cfg):
    for seed in range(30):
        choice = choose_ego(cfg.ego, make_rng(seed))
        base = cfg.ego.mounts[choice.blueprint]
        assert abs(choice.mount.z_m - base.z_m) <= cfg.ego.mount_jitter.z_m
        assert abs(choice.mount.yaw_deg) <= cfg.ego.mount_jitter.yaw_deg


def test_scene_meta_has_contract_keys(cfg):
    request = SceneRequest("s", "door_opening", "train", 3)
    plan = plan_scene(request, cfg, load_scenario_config("door_opening"), load_splits())
    meta = build_scene_meta(plan, cfg, 42, None, "abc")
    assert set(RAW_SCENE_META_KEYS) <= set(meta) and meta["ego"]["actor_id"] == 42


def test_dash360_specs(cfg):
    choice = choose_ego(cfg.ego, make_rng(0))
    specs = all_camera_specs(cfg.rigs, choice.mount)
    assert len(specs) == 12  # 6 faces x (rgb, instance)
    front = [s for s in specs if s.channel == "CUBE_F" and s.sensor_type == "rgb"][0]
    assert front.location_m == (choice.mount.x_m, choice.mount.y_m, choice.mount.z_m)
    assert front.rotation_deg[1] == choice.mount.yaw_deg
