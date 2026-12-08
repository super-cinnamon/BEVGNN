"""
resample.py

Samples a source frame along output rays (spec §9.2):
- source = the 6-face cube (synthetic) or an equirect panorama (real footage);
- images: bilinear (cv2.remap); masks: nearest (NumPy indexing, any integer dtype).

A ray is taken from the cube face whose forward axis is closest to it (largest dot
product); within the face it is projected with the face's 90-degree pinhole model.
Pixel coordinates are continuous (pixel centre at i + 0.5), cv2 uses i: hence the -0.5.

Inputs : rays [H, W, 3] (rig frame), cube faces {name: [S, S, C]} or panorama [Hp, Wp, C]
Outputs: resampled images / masks [H, W, C] (or [H, W])
Used by: formats/build_format.py
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ptw_risk.common.geometry.equirect import project_points_equirect
from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY
from ptw_risk.common.geometry.pinhole import intrinsics_from_fov, project_points_pinhole
from ptw_risk.common.geometry.rotations import ypr_to_matrix
from ptw_risk.formats.config_schema import CubeSourceConfig

IMAGE, MASK = "image", "mask"
# Row length of the 2D lookup maps given to cv2.remap (implementation detail, not tunable).
REMAP_ROW_PX = 1024


@dataclass(frozen=True)
class SamplingMap:
    """
    Where each output pixel reads from.

    Attributes:
        face_idx: [H, W] int index into `face_names` (all 0 for a panorama source).
        uv:       [H, W, 2] continuous source pixel coordinates.
        face_names: names of the source faces (("panorama",) for a panorama source).
    """

    face_idx: np.ndarray
    uv: np.ndarray
    face_names: tuple[str, ...]


def face_rotations(cube: CubeSourceConfig) -> dict[str, np.ndarray]:
    """Rotation [3, 3] (face body -> rig) of every cube face."""
    return {name: ypr_to_matrix(np.deg2rad(f.yaw_deg), np.deg2rad(f.pitch_deg), np.deg2rad(f.roll_deg))
            for name, f in cube.faces.items()}


def assign_faces(rays: np.ndarray, rotations: list[np.ndarray]) -> np.ndarray:
    """
    Index of the face that sees each ray best.

    Args:
        rays:      [M, 3] rig-frame rays.
        rotations: per-face rotations (face body -> rig).

    Returns:
        [M] int face indices.
    """
    forwards = np.stack([rot[:, 0] for rot in rotations])  # [F, 3] face forward axes
    return np.argmax(rays @ forwards.T, axis=1)


def face_pixels(rays: np.ndarray, rotation: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Continuous pixel coordinates [M, 2] of rig-frame rays [M, 3] on one face."""
    optical = (rays @ rotation) @ R_OPTICAL_FROM_BODY.T  # rig -> face body -> optical
    uv, _, _ = project_points_pinhole(K, optical)
    return uv


def plan_cube_sampling(rays_hw: np.ndarray, cube: CubeSourceConfig) -> SamplingMap:
    """
    Sampling map from a cube source for rays [H, W, 3].
    """
    names = tuple(cube.faces)
    rotations = face_rotations(cube)
    K = intrinsics_from_fov(cube.face_size_px, cube.face_size_px, np.deg2rad(cube.fov_deg))
    rays = rays_hw.reshape(-1, 3)
    face_idx = assign_faces(rays, [rotations[n] for n in names])
    uv = np.zeros((len(rays), 2))
    for i, name in enumerate(names):
        chosen = face_idx == i
        uv[chosen] = face_pixels(rays[chosen], rotations[name], K)
    return SamplingMap(face_idx.reshape(rays_hw.shape[:2]), uv.reshape(*rays_hw.shape[:2], 2), names)


def plan_panorama_sampling(rays_hw: np.ndarray, pano_width_px: int, pano_height_px: int) -> SamplingMap:
    """Sampling map from an equirect panorama source for rays [H, W, 3]."""
    uv, _ = project_points_equirect(rays_hw.reshape(-1, 3), pano_width_px, pano_height_px)
    return SamplingMap(np.zeros(rays_hw.shape[:2], dtype=int), uv.reshape(*rays_hw.shape[:2], 2), ("panorama",))


def remap_bilinear(source: np.ndarray, uv: np.ndarray, border: int) -> np.ndarray:
    """
    Bilinear lookup of continuous coordinates uv [M, 2] in source [Hs, Ws, ...] -> [M, ...].

    cv2.remap limits each map dimension to 32767, so the M lookups are laid out as rows of
    REMAP_ROW_PX entries (padded) instead of one long column.
    """
    n_points = len(uv)
    n_rows = -(-n_points // REMAP_ROW_PX)  # ceil division
    padded = np.zeros((n_rows * REMAP_ROW_PX, 2))
    padded[:n_points] = uv
    map_x = (padded[:, 0] - 0.5).astype(np.float32).reshape(n_rows, REMAP_ROW_PX)
    map_y = (padded[:, 1] - 0.5).astype(np.float32).reshape(n_rows, REMAP_ROW_PX)
    out = cv2.remap(source, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border)
    return out.reshape((n_rows * REMAP_ROW_PX,) + source.shape[2:])[:n_points]


def lookup_nearest(source: np.ndarray, uv: np.ndarray, wrap_u: bool) -> np.ndarray:
    """Nearest lookup of uv [M, 2] in source [Hs, Ws, ...] -> [M, ...] (clamped, or wrapped in u)."""
    height, width = source.shape[:2]
    cols = np.floor(uv[:, 0]).astype(int)
    cols = np.mod(cols, width) if wrap_u else np.clip(cols, 0, width - 1)
    rows = np.clip(np.floor(uv[:, 1]).astype(int), 0, height - 1)
    return source[rows, cols]


def apply_sampling(sources: dict[str, np.ndarray], plan: SamplingMap, kind: str) -> np.ndarray:
    """
    Resample source images or masks with a sampling map.

    Args:
        sources: {face name: [Hs, Ws] or [Hs, Ws, C]} (one entry "panorama" for a panorama).
        plan:    sampling map of the output view.
        kind:    "image" (bilinear) or "mask" (nearest).

    Returns:
        [H, W] or [H, W, C], dtype of the sources.
    """
    is_pano = plan.face_names == ("panorama",)
    first = sources[plan.face_names[0]]
    out = np.zeros(plan.face_idx.shape + first.shape[2:], dtype=first.dtype)
    border = cv2.BORDER_WRAP if is_pano else cv2.BORDER_REPLICATE
    for i, name in enumerate(plan.face_names):
        chosen = plan.face_idx == i
        if not chosen.any():  # e.g. no pixel of a front view looks backwards
            continue
        uv = plan.uv[chosen]
        if kind == IMAGE:
            out[chosen] = remap_bilinear(sources[name], uv, border)
        elif kind == MASK:
            out[chosen] = lookup_nearest(sources[name], uv, wrap_u=is_pano)
        else:
            raise ValueError(f"unknown kind {kind!r}; expected {IMAGE!r} or {MASK!r}")
    return out
