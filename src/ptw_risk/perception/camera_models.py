"""
camera_models.py

One projection interface used by both calibration consumers of the official model, the
depth lift (Uni3DVoxelPoolDepth.coord_preparing) and the BEV cross-attention
(BEVFormerEncoder.point_sampling), so that pinhole and spherical (equirect) views share
one code path (spec §10.2).

- Pinhole: depth value = forward z in the optical frame (x right, y down, z forward).
- Equirect: depth value = straight-line range from the camera centre; pixel conventions of
  common/geometry/equirect.py (lon 0 forward at u = W/2, positive left).

All functions are pure PyTorch and differentiable where it makes sense; they agree
numerically with common/geometry/pinhole.py and common/geometry/equirect.py.

Inputs : ego-frame points [..., 3] (metres), CameraModel
Outputs: pixels u, v [...], depth value [...] (metres), validity [...]; unprojected points
Used by: official_projection.py, dataset.py, matching/ (box projection), tests
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY

CameraKind = Literal["pinhole", "equirect"]


@dataclass
class CameraModel:
    """
    One view's camera.

    Attributes:
        kind:             "pinhole" or "equirect".
        ego_from_cambody: [4, 4] pose of the camera body frame (x fwd, y left, z up) in ego.
        width_px, height_px: image size.
        K:                [3, 3] intrinsics (pinhole only, else None).
    """

    kind: CameraKind
    ego_from_cambody: Tensor
    width_px: int
    height_px: int
    K: Tensor | None = None


def camera_from_view(view: Any, rig_xyz_m: tuple[float, float, float]) -> CameraModel:
    """
    Build a CameraModel from a formats/virtual_sensors.ViewDef (or any object with the same
    attributes: camera_model, width_px, height_px, intrinsics(), pose_ego_from_cambody()).

    Args:
        view:      view definition.
        rig_xyz_m: camera centre in the ego frame, metres.

    Returns:
        CameraModel (float32 tensors).
    """
    K = view.intrinsics()
    return CameraModel(
        kind=view.camera_model,
        ego_from_cambody=torch.as_tensor(np.asarray(view.pose_ego_from_cambody(rig_xyz_m)), dtype=torch.float32),
        width_px=int(view.width_px),
        height_px=int(view.height_px),
        K=None if K is None else torch.as_tensor(np.asarray(K), dtype=torch.float32),
    )


def resized_camera(camera: CameraModel, width_px: int, height_px: int) -> CameraModel:
    """
    The same camera after its image is resized to (width_px, height_px).

    Pinhole intrinsics rows are scaled per axis (as the official apply_image_scale); an
    equirect view only needs the new size, its angles follow from u / W and v / H.
    """
    K = camera.K
    if K is not None:
        scale = K.new_tensor([width_px / camera.width_px, height_px / camera.height_px, 1.0])
        K = K * scale[:, None]
    return CameraModel(camera.kind, camera.ego_from_cambody, int(width_px), int(height_px), K)


def ego_to_body(points_ego: Tensor, camera: CameraModel) -> Tensor:
    """
    Express ego-frame points [..., 3] in the camera body frame [..., 3].

    p_body = R^T (p_ego - t), with (R, t) = ego_from_cambody.
    """
    pose = camera.ego_from_cambody.to(points_ego)
    return (points_ego - pose[:3, 3]) @ pose[:3, :3]


def body_to_ego(points_body: Tensor, camera: CameraModel) -> Tensor:
    """Inverse of `ego_to_body`: camera body points [..., 3] to ego [..., 3]."""
    pose = camera.ego_from_cambody.to(points_body)
    return points_body @ pose[:3, :3].T + pose[:3, 3]


def project(points_ego: Tensor, camera: CameraModel, eps_m: float = 1e-5) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Project ego-frame points into a view.

    Args:
        points_ego: [..., 3] metres, ego frame.
        camera:     CameraModel.
        eps_m:      minimum depth / range for a valid point (config: depth.eps_m).

    Returns:
        u, v:        [...] pixel coordinates (continuous, pixel centres at i + 0.5).
        depth_value: [...] metres (pinhole: forward z; equirect: range).
        valid:       [...] bool, in front of the camera (pinhole) / non-zero range, and
                     inside the image.
    """
    points_body = ego_to_body(points_ego, camera)
    if camera.kind == "pinhole":
        u, v, depth, front = project_body_pinhole(points_body, camera, eps_m)
    elif camera.kind == "equirect":
        u, v, depth, front = project_body_equirect(points_body, camera, eps_m)
    else:
        raise ValueError(f"unknown camera model {camera.kind!r}")
    inside = (u >= 0) & (u < camera.width_px) & (v >= 0) & (v < camera.height_px)
    return u, v, depth, front & inside


def project_body_pinhole(points_body: Tensor, camera: CameraModel, eps_m: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pinhole projection of body-frame points [..., 3]; depth = optical z (spec §10.2)."""
    points_opt = points_body @ torch.as_tensor(R_OPTICAL_FROM_BODY, dtype=points_body.dtype, device=points_body.device).T
    depth = points_opt[..., 2]
    front = depth > eps_m
    safe = torch.where(front, depth, torch.ones_like(depth))
    K = camera.K.to(points_body)
    u = K[0, 0] * points_opt[..., 0] / safe + K[0, 1] * points_opt[..., 1] / safe + K[0, 2]
    v = K[1, 1] * points_opt[..., 1] / safe + K[1, 2]
    return u, v, depth, front


def project_body_equirect(points_body: Tensor, camera: CameraModel, eps_m: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Equirect projection of body-frame points [..., 3]; depth = range (spec §10.2)."""
    x, y, z = points_body[..., 0], points_body[..., 1], points_body[..., 2]
    lon = torch.atan2(y, x)
    lat = torch.atan2(z, torch.hypot(x, y))
    width, height = camera.width_px, camera.height_px
    # Same formula as common/geometry/equirect.lonlat_to_pixel.
    u = torch.remainder(width / 2.0 - lon / (2.0 * math.pi) * width, width)
    v = height / 2.0 - lat / math.pi * height
    rng = points_body.norm(dim=-1)
    return u, v, rng, rng > eps_m


def unproject(u: Tensor, v: Tensor, depth_value: Tensor, camera: CameraModel) -> Tensor:
    """
    Lift pixels with a depth value back to ego-frame points (inverse of `project`).

    Args:
        u, v:        [...] pixel coordinates.
        depth_value: [...] metres (pinhole: forward z; equirect: range).
        camera:      CameraModel.

    Returns:
        points_ego: [..., 3] metres.
    """
    if camera.kind == "pinhole":
        points_body = unproject_body_pinhole(u, v, depth_value, camera)
    elif camera.kind == "equirect":
        points_body = unproject_body_equirect(u, v, depth_value, camera)
    else:
        raise ValueError(f"unknown camera model {camera.kind!r}")
    return body_to_ego(points_body, camera)


def unproject_body_pinhole(u: Tensor, v: Tensor, depth: Tensor, camera: CameraModel) -> Tensor:
    """Body-frame points [..., 3] whose optical z equals `depth` at pixels (u, v)."""
    K = camera.K.to(u)
    y_opt = (v - K[1, 2]) / K[1, 1]
    x_opt = (u - K[0, 2] - K[0, 1] * y_opt) / K[0, 0]
    points_opt = torch.stack([x_opt * depth, y_opt * depth, depth], dim=-1)
    return points_opt @ torch.as_tensor(R_OPTICAL_FROM_BODY, dtype=u.dtype, device=u.device)


def unproject_body_equirect(u: Tensor, v: Tensor, rng_m: Tensor, camera: CameraModel) -> Tensor:
    """Body-frame points [..., 3] at range `rng_m` along the panorama rays through (u, v)."""
    lon = (camera.width_px / 2.0 - u) / camera.width_px * 2.0 * math.pi
    lat = (camera.height_px / 2.0 - v) / camera.height_px * math.pi
    direction = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], dim=-1)
    return direction * rng_m[..., None]


def lidar2img_matrix(camera: CameraModel) -> Tensor:
    """
    The official 4x4 "lidar2img" matrix of a pinhole view, with lidar = ego (lidar2ego = I).

    The official pinhole path stays untouched for pinhole formats: P = [K 0; 0 1] @ T_opt_ego.

    Returns:
        [4, 4] float32.
    """
    if camera.kind != "pinhole":
        raise ValueError("lidar2img exists only for pinhole views; equirect goes through official_projection.py")
    pose = camera.ego_from_cambody
    r_opt = torch.as_tensor(R_OPTICAL_FROM_BODY, dtype=pose.dtype)
    opt_from_ego = torch.eye(4, dtype=pose.dtype)
    opt_from_ego[:3, :3] = r_opt @ pose[:3, :3].T
    opt_from_ego[:3, 3] = -opt_from_ego[:3, :3] @ pose[:3, 3]
    viewpad = torch.eye(4, dtype=pose.dtype)
    viewpad[:3, :3] = camera.K.to(pose.dtype)
    return viewpad @ opt_from_ego
