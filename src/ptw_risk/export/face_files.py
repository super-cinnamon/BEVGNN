"""
face_files.py

Copies the per-face files of one sample into the dataset layout (RGB, instance PNG) and
derives the ego mask and visibility rows from the instance image in the same pass.
Faces are filed under their corrected channel name (channels.py).

Inputs : raw scene folder, frame number, FaceCalibration, data root, config
Outputs: files under samples/; visibility rows; relative file paths for sample_data
Used by: export_scene.py
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from ptw_risk.common.io.mask_io import read_instance_png, write_mask
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.raw_format import IMAGES_DIR, INSTANCE_DIR, frame_file_name
from ptw_risk.export.channels import FaceCalibration
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.ego_masks import ego_mask
from ptw_risk.export.file_layout import face_of_channel, sample_file_rel
from ptw_risk.export.visibility import face_visibility, visibility_rows

log = get_logger(__name__)


@dataclass
class FaceJob:
    """One face of one sample to export."""

    scene_dir: Path
    scene_name: str
    frame: int
    sample_tok: str
    calib: FaceCalibration


@dataclass
class FaceOutput:
    """Result of exporting one face: relative paths (None if missing) and visibility rows."""

    rgb_rel: str | None
    inst_rel: str | None
    visibility: list[dict]


def raw_face_path(job: FaceJob, folder: str, ext: str) -> Path:
    """Raw image / instance file of a face."""
    return job.scene_dir / folder / f"CUBE_{job.calib.raw_face}" / frame_file_name(job.frame, ext)


def copy_file(src: Path, data_root: Path, rel: str) -> str | None:
    """Copy `src` to <data_root>/<rel>; None (and a debug log) when `src` is missing."""
    if not src.exists():
        log.debug("missing raw file %s", src)
        return None
    dst = data_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return rel


def export_face(job: FaceJob, data_root: Path, agent_tokens: dict[int, str], ego_actor_id: int,
                cfg: ExportConfig) -> FaceOutput:
    """
    Export one face: copy RGB + instance, write the ego mask, compute visibility.

    Args:
        job:          face to export.
        data_root:    dataset root.
        agent_tokens: actor id -> instance token of non-ego agents.
        ego_actor_id: CARLA id of the ego.
        cfg:          export config.
    """
    face = face_of_channel(job.calib.channel)
    rgb_rel = copy_file(raw_face_path(job, IMAGES_DIR, cfg.image_ext), data_root,
                        sample_file_rel("CUBE", face, job.scene_name, job.frame, cfg.image_ext))
    inst_src = raw_face_path(job, INSTANCE_DIR, cfg.mask_ext)
    inst_rel = copy_file(inst_src, data_root, sample_file_rel("INST", face, job.scene_name, job.frame, cfg.mask_ext))
    if inst_rel is None:
        return FaceOutput(rgb_rel, None, [])
    tags, ids = read_instance_png(inst_src)
    mask = ego_mask(tags, ids, ego_actor_id, cfg.semantic_tags.rider, cfg.ego_mask_values)
    write_mask(mask, data_root / sample_file_rel("EGO", face, job.scene_name, job.frame, cfg.mask_ext))
    hits = face_visibility(ids, set(agent_tokens))
    return FaceOutput(rgb_rel, inst_rel, visibility_rows(job.sample_tok, face, hits, agent_tokens))
