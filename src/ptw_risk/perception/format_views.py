"""
format_views.py

View providers: sample_token -> list[ViewInput] (name, view tag, image file, camera model),
for our CARLA formats and for nuScenes (spec §10.2 dataset.py).

- CARLA formats: views from formats/virtual_sensors.load_views; images written by
  formats/run.py at <data_root>/<formats_subdir>/<format>/<condition>/IMG_<VIEW>/<stem>.jpg,
  where <stem> is the stem of the sample's CUBE_F file; all views share the rig centre
  (calibrated_sensor translation of `rig_channel`). The official processor snaps each
  image to whole 32 px merge blocks and caps it at its pixel limit (smart_resize), so the
  camera model describes the image the model actually sees, not the file on disk.
- nuScenes: the six cameras; intrinsics are rescaled to the model input size, as the
  official code folds the resize into lidar2img (geometry.apply_image_scale).

Inputs : nuScenes-style tables, ViewDef lists, DataLayoutConfig
Outputs: view-provider callables; CameraModel helpers
Used by: run_stage1.py, inference.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ptw_risk.common.geometry.frames import R_OPTICAL_FROM_BODY
from ptw_risk.common.geometry.rotations import quaternion_to_matrix
from ptw_risk.common.io.mask_io import read_mask
from ptw_risk.perception.camera_models import CameraModel, camera_from_view, resized_camera
from ptw_risk.perception.config_schema import DataLayoutConfig
from ptw_risk.perception.dataset import ViewInput

ViewProvider = Callable[[str], list[ViewInput]]


def sample_data_by_channel(tables: dict[str, dict[str, dict]]) -> dict[tuple[str, str], dict]:
    """Index sample_data rows by (sample_token, channel)."""
    return {(row["sample_token"], row["channel"]): row for row in tables["sample_data"].values() if "channel" in row}


def rig_xyz_m(sd_row: dict, tables: dict[str, dict[str, dict]]) -> tuple[float, float, float]:
    """Rig centre in the ego frame: translation of the channel's calibrated_sensor, metres."""
    calib = tables["calibrated_sensor"][sd_row["calibrated_sensor_token"]]
    return tuple(float(v) for v in calib["translation"])


def format_image_path(formats_root: Path, format_name: str, condition: str, view: str, stem: str) -> Path:
    """Image of one view of one frame, as written by formats/run.py."""
    return Path(formats_root) / format_name / condition / f"IMG_{view.upper()}" / f"{stem}.jpg"


def model_input_size(width_px: int, height_px: int, max_pixels: int) -> tuple[int, int]:
    """
    (width, height) the official PerceptionProcessor feeds the model for an image of this size.

    Its smart_resize (factor = patch 16 x merge 2) snaps to multiples of 32 and caps the
    pixel count at `max_pixels` (config processor_max_pixels, load_model.raise_processor_pixel_cap);
    the ViT feature grid, hence the depth-lift frustum, follows this size.
    """
    from qwen_drive_perception.dataset import smart_resize

    original = getattr(smart_resize, "__wrapped_original__", smart_resize)
    height, width = original(int(height_px), int(width_px), max_pixels=int(max_pixels))
    return int(width), int(height)


def model_input_camera(camera: CameraModel, max_pixels: int) -> CameraModel:
    """`camera` rescaled to the processor's input size (`model_input_size`)."""
    width, height = model_input_size(camera.width_px, camera.height_px, max_pixels)
    if (width, height) == (camera.width_px, camera.height_px):
        return camera
    return resized_camera(camera, width, height)


def make_carla_view_provider(tables: dict[str, dict[str, dict]], views: list[Any], data_root: Path,
                             layout: DataLayoutConfig, max_pixels: int) -> ViewProvider:
    """
    View provider of one CARLA format.

    Args:
        tables:    our exported tables (dataset.load_tables).
        views:     formats/virtual_sensors.ViewDef list of the format and condition.
        data_root: paths.data_root.
        layout:    data layout config.
        max_pixels: processor pixel cap (QwenDriveConfig.processor_max_pixels).
    """
    by_channel = sample_data_by_channel(tables)
    formats_root = Path(data_root) / layout.formats_subdir

    def provide(sample_token: str) -> list[ViewInput]:
        sd_row = by_channel[(sample_token, layout.rig_channel)]
        stem, rig = Path(sd_row["filename"]).stem, rig_xyz_m(sd_row, tables)
        return [ViewInput(v.view, v.view_tag,
                          format_image_path(formats_root, v.format_name, layout.condition, v.view, stem),
                          model_input_camera(camera_from_view(v, rig), max_pixels)) for v in views]

    return provide


def scaled_camera(K: np.ndarray, pose_ego_from_cambody: np.ndarray, src_size: tuple[int, int],
                  dst_size: tuple[int, int]) -> CameraModel:
    """
    Pinhole CameraModel of an image resized from src_size to dst_size (width, height).

    The intrinsics rows are scaled like the official apply_image_scale.
    """
    scale = np.diag([dst_size[0] / src_size[0], dst_size[1] / src_size[1], 1.0])
    return CameraModel("pinhole", torch.as_tensor(pose_ego_from_cambody, dtype=torch.float32),
                       dst_size[0], dst_size[1], torch.as_tensor(scale @ np.asarray(K), dtype=torch.float32))


def nuscenes_body_pose(calib: dict) -> np.ndarray:
    """Pose [4, 4] of the camera body frame in ego from a nuScenes calibrated_sensor row (optical pose)."""
    pose = np.eye(4)
    pose[:3, :3] = quaternion_to_matrix(np.asarray(calib["rotation"], dtype=float)) @ R_OPTICAL_FROM_BODY
    pose[:3, 3] = calib["translation"]
    return pose


def make_nuscenes_view_provider(tables: dict[str, dict[str, dict]], nuscenes_root: Path, layout: DataLayoutConfig,
                                model_size: tuple[int, int]) -> ViewProvider:
    """
    View provider of nuScenes keyframes (six cameras, rescaled to `model_size` = (W, H)).
    """
    by_channel = sample_data_by_channel(tables)

    def provide(sample_token: str) -> list[ViewInput]:
        out = []
        for channel, tag in layout.nuscenes_view_tags.items():
            sd_row = by_channel[(sample_token, channel)]
            calib = tables["calibrated_sensor"][sd_row["calibrated_sensor_token"]]
            camera = scaled_camera(np.asarray(calib["camera_intrinsic"]), nuscenes_body_pose(calib),
                                   (sd_row["width"], sd_row["height"]), model_size)
            out.append(ViewInput(channel, tag, Path(nuscenes_root) / sd_row["filename"], camera))
        return out

    return provide


def map_labels_with_validity(labels: np.ndarray, valid_bits: np.ndarray, ignore_index: int) -> np.ndarray:
    """
    Map class raster with cells set to `ignore_index` where the cell's class is invalid
    (bit k of the validity raster, export/bev_maps/validity.py).

    Args:
        labels:     [400, 200] class indices.
        valid_bits: [400, 200] uint8 bit-field.
    """
    valid = (valid_bits.astype(np.int64) >> labels.astype(np.int64)) & 1
    return np.where(valid.astype(bool), labels.astype(np.int64), ignore_index)


def make_map_provider(data_root: Path, layout: DataLayoutConfig, ignore_index: int) -> Callable[[str], np.ndarray | None]:
    """Map-label provider for our export (None when a sample has no raster)."""
    def provide(sample_token: str) -> np.ndarray | None:
        path = Path(data_root) / layout.map_subdir / f"{sample_token}.png"
        valid = Path(data_root) / layout.map_valid_subdir / f"{sample_token}.png"
        if not path.exists():
            return None
        labels = read_mask(path)
        return map_labels_with_validity(labels, read_mask(valid), ignore_index) if valid.exists() else labels

    return provide
