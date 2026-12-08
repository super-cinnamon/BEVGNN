"""
lean_pose.py

Kinematic lean of the ego PTW (spec §5.2): theta = atan(v * yaw_rate / g), positive when
leaning left (into a left turn; right-handed yaw rate is positive to the left).

Option B (default): lean stored as metadata only; cameras are attached to the upright ego.
Option A' (test):   the ego is posed with the lean, the cameras stay level and sit at the
                    leaned mount position: lateral shift = mount_height * sin(theta)
                    towards the inside of the turn, height = mount_height * cos(theta).

Inputs : speed (m/s), yaw rate (rad/s, right-handed), mount (ego frame, metres)
Outputs: lean (rad), leaned mount position (ego frame, metres), CARLA camera pose
Used by: generation/recorder.py, generation/pass2_render.py
"""
from __future__ import annotations

import numpy as np

from ptw_risk.generation.spawn_geometry import ego_offset_to_carla


def lean_angle_rad(speed_mps: float, yaw_rate_rps: float, gravity_mps2: float) -> float:
    """
    Steady-state lean angle of a two-wheeler in a turn.

    Args:
        speed_mps:    forward speed, m/s.
        yaw_rate_rps: yaw rate, rad/s, right-handed (positive = turning left).
        gravity_mps2: gravitational acceleration (config: world.gravity_mps2).

    Returns:
        theta, radians, positive = leaning left.

    Example:
        v = 10 m/s, yaw rate = 0.981 rad/s, g = 9.81 -> atan(1) = pi/4.
    """
    return float(np.arctan(speed_mps * yaw_rate_rps / gravity_mps2))


def leaned_mount_position(mount_xyz_ego_m: np.ndarray, lean_rad: float) -> np.ndarray:
    """
    Position of a mount point after the bike leans about its ground contact line (x axis).

    Args:
        mount_xyz_ego_m: [3] mount in the upright ego frame (x fwd, y left, z up), metres.
        lean_rad:        lean, radians, positive = left.

    Returns:
        [3] leaned position: y shifted by z * sin(theta) towards the lean side,
        z = y_0 * sin + z * cos with the usual rotation (y_0 is usually ~0).
    """
    x, y, z = mount_xyz_ego_m
    c, s = np.cos(lean_rad), np.sin(lean_rad)
    # Leaning left is a negative roll about +x: (y, z) -> (y c + z s, -y s + z c).
    return np.array([x, y * c + z * s, -y * s + z * c])


def level_camera_location_carla(ego_loc_carla: np.ndarray, ego_yaw_deg_carla: float,
                                mount_xyz_ego_m: np.ndarray, lean_rad: float) -> np.ndarray:
    """
    CARLA world location of a level camera at the leaned mount (option A').

    Args:
        ego_loc_carla:     [3] ego actor location, CARLA world, metres.
        ego_yaw_deg_carla: ego yaw, CARLA degrees.
        mount_xyz_ego_m:   [3] upright mount in the right-handed ego frame, metres.
        lean_rad:          lean, radians, positive = left.

    Returns:
        [3] CARLA world location of the camera rig centre.
    """
    leaned = leaned_mount_position(mount_xyz_ego_m, lean_rad)
    location = ego_offset_to_carla(ego_loc_carla, ego_yaw_deg_carla, leaned[0], leaned[1])
    location[2] = ego_loc_carla[2] + leaned[2]
    return location


def lean_to_carla_roll_deg(lean_rad: float) -> float:
    """
    CARLA roll (deg) that poses the ego with a given lean.

    Right-handed roll of a left lean is -theta; CARLA keeps roll unchanged (spec §4).
    VERIFY (spec §22): check the visual lean direction on one rendered frame.
    """
    return float(-np.rad2deg(lean_rad))
