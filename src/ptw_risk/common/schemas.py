"""
schemas.py

Column lists of the tables shared between tasks (spec §6.3). Producers write exactly these
columns; consumers may rely on them. Keeping them in one place avoids silent renames.

All positions / velocities are in the right-handed *global* frame unless the column name
says otherwise (spec §4). Times are int64 microseconds (`t_us`).

Inputs : none
Outputs: constants
Used by: export/, labels/, graphs/, real_data/, audit/
"""
from __future__ import annotations

# One row per actor per simulator tick (10 Hz); includes the ego (is_ego = True).
AGENT_STATE_COLUMNS = [
    "scene_token", "sample_token", "frame", "t_us", "instance_token", "actor_id", "category", "is_ego",
    "x_m", "y_m", "z_m", "yaw_rad", "pitch_rad", "roll_rad",
    "vx_mps", "vy_mps", "vz_mps", "ax_mps2", "ay_mps2", "az_mps2", "yaw_rate_rps",
    "w_m", "l_m", "h_m",
]

# One row per ordered pair (sender, receiver) within the pair radius at a sample (spec §7).
PAIR_LABEL_COLUMNS = [
    "scene_token", "sample_token", "sender_instance", "receiver_instance",
    "min_gap_m", "t_min_s", "dspeed_mps", "collision", "y_conflict", "risk_level", "future_complete",
    "ttc_s",  # time until the gap first falls below the pair's conflict gap (NaN: never within the horizon)
]

# One row per instance per sample (spec §7, actions.py).
ACTION_COLUMNS = ["scene_token", "sample_token", "instance_token", "action", "action_id"]

# One row per sample (spec §6.3).
EGO_STATE_COLUMNS = [
    "scene_token", "sample_token", "t_us", "x_m", "y_m", "z_m", "yaw_rad",
    "speed_mps", "accel_mps2", "yaw_rate_rps", "lean_true_rad", "lean_imu_rad",
    "throttle", "steer", "brake",
]

# One row per IMU tick.
IMU_COLUMNS = ["scene_token", "t_us", "acc_x_mps2", "acc_y_mps2", "acc_z_mps2", "gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]

# One row per instance per cube face per sample.
VISIBILITY_COLUMNS = ["sample_token", "instance_token", "face", "visible_px", "x1", "y1", "x2", "y2"]

# One row per annotation (instance at a sample).
LANE_COLUMNS = ["sample_token", "instance_token", "road_id", "lane_id", "lane_type", "is_junction"]

# One row per event; participants is a ';'-separated list of instance tokens.
EVENT_COLUMNS = ["scene_token", "event_type", "t_us", "sample_token", "participants", "source"]

# One row per view of a format.
VIRTUAL_SENSOR_COLUMNS = [
    "format", "view", "camera_model", "yaw_rad", "pitch_rad", "fov_rad", "width_px", "height_px", "view_tag",
]

# One row per fine class.
CATEGORY_MAP_COLUMNS = ["fine_class", "qwen_class", "coco_id"]

# Ego instances carry these category names (spec §6.2).
EGO_CATEGORIES = ("ego.motorcycle", "ego.rider")
