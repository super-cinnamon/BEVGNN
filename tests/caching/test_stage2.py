"""End-to-end Stage 2 with fake perception, fake tracks and fake labels."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ptw_risk.caching.adapters import Runners
from ptw_risk.caching.cache_paths import ext_table_path, graph_cache_path
from ptw_risk.caching.cleanup import cleanup_images, scenes_to_clean
from ptw_risk.caching.config_schema import load_caching_config
from ptw_risk.caching.recall_check import graph_recall
from ptw_risk.caching.run_graph_cache import GraphBuildConfig, load_graph_cache
from ptw_risk.caching.stage2 import Stage2Configs, run_scenes
from ptw_risk.common.config import load_paths
from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.io.parquet_io import write_table
from ptw_risk.common.records import FrameQueries
from ptw_risk.common.schemas import ACTION_COLUMNS, AGENT_STATE_COLUMNS, EGO_STATE_COLUMNS, LANE_COLUMNS, PAIR_LABEL_COLUMNS
from ptw_risk.common.tokens import instance_token, sample_token, scene_token
from ptw_risk.graphs.config_schema import load_builder_config, load_features_config
from ptw_risk.matching.config_schema import load_matching_config
from ptw_risk.matching.project_boxes import project_boxes_equirect

SCENE, N_SAMPLES, EGO_SPEED, CAR_X0, CAR_SPEED = "scene_test", 6, 5.0, 20.0, -5.0
DT = 0.1
EGO_TOKEN, CAR_TOKEN = instance_token(SCENE, 1), instance_token(SCENE, 2)


def car_x_global(k):
    return CAR_X0 + CAR_SPEED * DT * k


def ego_x_global(k):
    return EGO_SPEED * DT * k


def agent_row(k, token, actor_id, x, vx, is_ego):
    row = dict.fromkeys(AGENT_STATE_COLUMNS, 0.0)
    row.update(scene_token=scene_token(SCENE), sample_token=sample_token(SCENE, k), frame=k, t_us=k * 100_000,
               instance_token=token, actor_id=actor_id, category="car", is_ego=is_ego, x_m=x, vx_mps=vx,
               w_m=2.0, l_m=4.0, h_m=1.5, z_m=0.75)
    return row


def write_tables(data_root):
    """Ego and a car approaching head-on on the same lane; every sample is a conflict."""
    agents, egos, pairs, actions, lanes = [], [], [], [], []
    for k in range(N_SAMPLES):
        s = sample_token(SCENE, k)
        agents += [agent_row(k, EGO_TOKEN, 1, ego_x_global(k), EGO_SPEED, True),
                   agent_row(k, CAR_TOKEN, 2, car_x_global(k), CAR_SPEED, False)]
        ego = dict.fromkeys(EGO_STATE_COLUMNS, 0.0)
        ego.update(scene_token=scene_token(SCENE), sample_token=s, t_us=k * 100_000, x_m=ego_x_global(k), speed_mps=EGO_SPEED)
        egos.append(ego)
        for snd, rcv in ((CAR_TOKEN, EGO_TOKEN), (EGO_TOKEN, CAR_TOKEN)):
            pair = dict.fromkeys(PAIR_LABEL_COLUMNS, 0)
            pair.update(scene_token=scene_token(SCENE), sample_token=s, sender_instance=snd, receiver_instance=rcv,
                        y_conflict=True, future_complete=True, collision=False)
            pairs.append(pair)
        actions.append([scene_token(SCENE), s, CAR_TOKEN, "moving", 0])
        lanes += [[s, EGO_TOKEN, 5, -1, "driving", False], [s, CAR_TOKEN, 5, -1, "driving", False]]
    for name, df in (("agent_state", pd.DataFrame(agents)), ("ego_state", pd.DataFrame(egos)),
                     ("pair_label", pd.DataFrame(pairs)), ("action", pd.DataFrame(actions, columns=ACTION_COLUMNS)),
                     ("lane", pd.DataFrame(lanes, columns=LANE_COLUMNS))):
        write_table(df, ext_table_path(data_root, name, SCENE))


def fake_perceive(fmt, scene, token):
    """One true detection of the car (ego frame) and one low-confidence ghost."""
    k = next(i for i in range(N_SAMPLES) if sample_token(SCENE, i) == token)
    boxes = np.zeros((2, 10))
    boxes[:, 3:6] = [2.0, 4.0, 1.5]
    boxes[:, 7] = 1.0
    boxes[0, :3] = [car_x_global(k) - ego_x_global(k), 0.0, 0.75]
    boxes[1, :3] = [-30.0, 10.0, 0.75]
    return FrameQueries(token, np.ones((2, 8), np.float32), boxes, np.zeros((2, 8)), np.array([0.9, 0.05]),
                        np.zeros((6, 4, 2)))


def fake_track(scene):
    """The tracker sees the car as track 11 on every frame, slightly offset from the projected box."""
    cfg = load_matching_config()
    rows = []
    for k in range(N_SAMPLES):
        car_box = fake_perceive("", scene, sample_token(SCENE, k)).boxes[:1]
        x1, y1, x2, y2 = project_boxes_equirect(car_box, np.asarray(cfg.camera_xyz_m), cfg.equirect_width_px,
                                                cfg.equirect_height_px)[0]
        rows.append({"frame": k + 1, "track_id": 11, "x": x1 + 3.0, "y": y1, "w": x2 - x1, "h": y2 - y1, "cls": 3})
    return pd.DataFrame(rows)


@pytest.fixture()
def ctx(tmp_path):
    paths = replace(load_paths(), data_root=tmp_path / "data", cache_root=tmp_path / "cache",
                    graph_root=tmp_path / "graphs", raw_root=tmp_path / "raw")
    caching = replace(load_caching_config(), edge_rules=["future_closeness", "knn"])
    graph = GraphBuildConfig(load_builder_config(), replace(load_features_config(), query_dim=8),
                             BevGrid(-2.0, 2.0, -1.0, 1.0, 1.0))
    write_tables(paths.data_root)
    return Stage2Configs(caching, load_matching_config(), graph, n_actions=8), paths


def test_stage2_end_to_end(ctx):
    cfgs, paths = ctx
    recall = run_scenes([SCENE], "cube4", Runners(fake_perceive, fake_track), ctx)
    assert recall == {SCENE: {"future_closeness": 1.0, "knn": 1.0}}
    graphs = load_graph_cache(graph_cache_path(paths.graph_root, "cube4", cfgs.caching.model_version,
                                               "future_closeness", SCENE))
    assert len(graphs) == N_SAMPLES and graph_recall(graphs) == 1.0
    last = graphs[-1]
    assert last.num_nodes == 2  # ego + car; the ghost is below the confidence floor
    assert last.track_id.tolist() == [cfgs.graph.features.ego_track_id, 11]
    assert last.y_pair.tolist() == [1.0, 1.0] and last.y_scene.tolist() == [1.0]
    assert last.y_action.tolist() == [-1, 0]
    assert last.hist_valid[1].all()
    # Kalman velocity of the tracked car, rotated into the ego frame: about -5 m/s.
    assert abs(float(last.vel[1, 0]) - CAR_SPEED) < 1.0


def test_cleanup(tmp_path):
    for scene in ("a", "b"):
        (tmp_path / scene / "images").mkdir(parents=True)
        (tmp_path / scene / "recorder.log").write_text("x")
    targets = cleanup_images(tmp_path, scenes_to_clean(["a", "b"], keep={"b"}), ["images", "inst"], dry_run=True)
    assert targets == [tmp_path / "a" / "images"] and (tmp_path / "a" / "images").exists()
    cleanup_images(tmp_path, ["a"], ["images"], dry_run=False)
    assert not (tmp_path / "a" / "images").exists() and (tmp_path / "a" / "recorder.log").exists()
