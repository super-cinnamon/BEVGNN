"""Node state, cards, map lookup, ego node, Kalman velocities and history stacking."""
from dataclasses import replace

import numpy as np

from ptw_risk.common.geometry.bev_grid import BevGrid
from ptw_risk.common.geometry.frames import level_ego_pose
from ptw_risk.common.records import FrameQueries
from ptw_risk.graphs.agents_from_queries import DetectionMatches, agents_from_queries
from ptw_risk.graphs.config_schema import load_features_config
from ptw_risk.graphs.ego_node import EgoInputs
from ptw_risk.graphs.frame_agents import reexpress
from ptw_risk.graphs.history import stack_history
from ptw_risk.graphs.map_under_agent import map_probs_under_agents
from ptw_risk.graphs.node_input import card_dim, node_cards
from ptw_risk.graphs.node_state import node_state
from ptw_risk.graphs.track_velocity import apply_track_velocities
from tests.fixtures.reference_scene import make_frame_agents

CFG = load_features_config()
SMALL = replace(CFG, query_dim=4)
GRID = BevGrid(-2.0, 2.0, -1.0, 1.0, 1.0)  # 4 rows x 2 cols


def test_node_state_values():
    state = node_state(np.array([[25.0, -50.0]]), np.array([[15.0, 0.0]]), np.array([np.pi / 2]),
                       np.array([[2.5, 5.0]]), CFG.norm)
    assert np.allclose(state, [[0.5, -1.0, 0.5, 0.0, 0.0, 1.0, 0.5, 0.5]], atol=1e-6)


def test_card_dim_and_cards():
    agents = make_frame_agents(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros(3))
    cards = node_cards(agents, SMALL)
    assert cards.shape == (3, card_dim(4, 3, 2, True)) == (3, 4 + 8 + 3 + 1 + 2 + 2)
    assert cards[0, -1] == 1.0 and cards[1, -1] == 0.0
    assert node_cards(agents, replace(SMALL, use_query_vectors=False)).shape[1] == 16
    assert card_dim(256, 8, 6, True) == 281


def test_map_under_agent():
    probs = np.arange(16, dtype=float).reshape(2, 4, 2)  # M = 2 classes
    out = map_probs_under_agents(probs, np.array([[1.5, 0.5], [-1.5, -0.5], [9.0, 0.0]]), GRID)
    assert np.allclose(out, [[0, 8], [7, 15], [0, 0]])


def test_agents_from_queries_keeps_ego_first_and_drops_low_conf():
    boxes = np.zeros((3, 10))
    boxes[:, 0] = [5.0, 6.0, 7.0]
    boxes[:, 7] = 1.0  # cos yaw
    frame = FrameQueries("s", np.ones((3, 4)), boxes, np.zeros((3, 3)), np.array([0.9, 0.1, 0.5]),
                         np.zeros((2, 4, 2)))
    matches = DetectionMatches(np.array([4, -1, 5]), np.array(["g1", "", ""], object))
    ego = EgoInputs("s", np.eye(4), 7.0, np.array([0.8, 2.1]))
    agents = agents_from_queries(frame, matches, ego, GRID, SMALL, confidence_floor=0.2)
    assert agents.num_agents == 3 and agents.is_ego.tolist() == [True, False, False]
    assert agents.track_id.tolist() == [CFG.ego_track_id, 4, 5]
    assert np.allclose(agents.vel_mps[0], [7.0, 0.0]) and np.allclose(agents.query[0], 0.0)
    assert np.allclose(agents.class_probs[1], 0.5)  # sigmoid(0)


def test_reexpress_into_moved_ego_frame():
    pose_then = level_ego_pose(0.0, 0.0, 0.0, 0.0)
    pose_now = level_ego_pose(10.0, 0.0, 0.0, np.pi / 2)  # moved 10 m, turned left
    agents = make_frame_agents(np.array([[0.0, 0.0], [10.0, 5.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]),
                               np.zeros(2), pose=pose_then)
    now = reexpress(agents, pose_now)
    assert np.allclose(now.pos_m[1], [5.0, 0.0]) and np.allclose(now.vel_mps[0], [0.0, -1.0])
    assert np.isclose(now.yaw_rad[1], -np.pi / 2)


def scene_frames(n_frames: int, speed_mps: float = 3.0):
    """Static ego at the origin; track 1 moves along +x at `speed_mps`; track 2 appears late."""
    frames = []
    for k in range(n_frames):
        pos = np.array([[0.0, 0.0], [k * speed_mps * CFG.kalman.dt_s, 2.0], [-5.0, 0.0]])
        track = np.array([CFG.ego_track_id, 1, 2 if k == n_frames - 1 else -1])
        frames.append(make_frame_agents(pos, np.zeros((3, 2)), np.zeros(3), sample_token=f"s{k}", track_id=track))
    return frames


def test_kalman_velocity_converges():
    frames = apply_track_velocities(scene_frames(30), CFG.kalman)
    assert not frames[0].has_history[1] and frames[1].has_history[1]
    assert np.allclose(frames[-1].vel_mps[1], [3.0, 0.0], atol=0.05)
    assert not frames[-1].has_history[2]  # first observation only
    assert np.allclose(frames[-1].vel_mps[0], 0.0)  # ego untouched


def test_history_stacking():
    frames = scene_frames(7)
    x_hist, valid = stack_history(frames, SMALL)
    assert x_hist.shape[:2] == (3, CFG.history_len)
    assert valid[0].all() and valid[1].all()
    assert valid[2].tolist() == [False] * (CFG.history_len - 1) + [True]
    # Track 1's x position (state column 4 = query_dim) grows by 0.3 m per frame.
    x_norm = x_hist[1, :, 4] * CFG.norm.pos_m
    assert np.allclose(np.diff(x_norm), 0.3, atol=1e-5)


def test_history_short_scene_pads_front():
    _, valid = stack_history(scene_frames(2), SMALL)
    assert valid[1].tolist() == [False] * (CFG.history_len - 2) + [True, True]
