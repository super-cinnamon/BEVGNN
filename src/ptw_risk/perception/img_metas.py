"""
img_metas.py

Builds the `img_metas` dict the official perception head consumes, for any of our formats.
We use the ego frame as the official "lidar" frame (lidar2ego = identity) and attach our
CameraModel list under "ptw_cameras" for the routed projections (official_projection.py).

Inputs : CameraModel list, view names, wrapper config
Outputs: img_metas dict (official keys + "ptw_cameras")
Used by: dataset.py, extract_queries.py, caching/run_perception_cache.py
"""
from __future__ import annotations

import torch

from ptw_risk.perception.camera_models import CameraModel, lidar2img_matrix
from ptw_risk.perception.config_schema import QwenDriveConfig
from ptw_risk.perception.official_projection import CAMERAS_KEY


def placeholder_lidar2img(camera: CameraModel) -> torch.Tensor:
    """
    lidar2img for one view: the real matrix for pinhole views, identity for equirect.

    The official view transform still reshapes "lidar2img" before calling coord_preparing,
    so every view needs a [4, 4] entry even when the routed projection ignores it.
    """
    if camera.kind == "pinhole":
        return lidar2img_matrix(camera)
    return torch.eye(4, dtype=torch.float32)


def build_img_metas(sample_token: str, view_names: list[str], cameras: list[CameraModel],
                    cfg: QwenDriveConfig) -> dict:
    """
    img_metas for one frame.

    Args:
        sample_token: dataset sample token.
        view_names:   one name per view (official "cam_order").
        cameras:      one CameraModel per view, same order.
        cfg:          wrapper config.

    Returns:
        dict with lidar2img [N, 4, 4], lidar2ego [N, 4, 4] (identity), img_shape [(H, W)] * N,
        cam_order, dataset_type, box_coord_system = "ego", sample_token, ptw_cameras.
    """
    num_views = len(cameras)
    return {
        "sample_token": sample_token,
        "dataset_type": cfg.img_metas_dataset_type,
        "cam_order": list(view_names),
        "lidar2img": torch.stack([placeholder_lidar2img(c) for c in cameras]),
        "lidar2ego": torch.eye(4, dtype=torch.float32).repeat(num_views, 1, 1),
        "img_shape": [(c.height_px, c.width_px) for c in cameras],
        "box_coord_system": "ego",
        CAMERAS_KEY: list(cameras),
    }


def prompt_content(view_names: list[str], view_tags: list[str]) -> list[dict]:
    """
    The official prompt content: a view-tag text item before each image item.

    Args:
        view_names: image keys in order.
        view_tags:  tag text per view (e.g. "<FRONT VIEW>", "<PANORAMA VIEW>").

    Returns:
        [{"text": tag}, {"image": name}, ...]
    """
    content: list[dict] = []
    for name, tag in zip(view_names, view_tags):
        content += [{"text": tag}, {"image": name}]
    return content
