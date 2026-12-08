"""
export_scene.py

Exports one raw scene: converts actors, computes ego poses and face calibrations, copies
images and writes ego masks, visibility, BEV maps, extension tables, GT MOT tracks and the
recorder log, and returns the scene's rows of the nuScenes JSON tables (which are written
once for the whole dataset by export_dataset.py).

Inputs : raw scene folder, split name, ExportDeps
Outputs: files under <data_root>; dict table name -> rows
Used by: export_dataset.py
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ptw_risk.common.dataset_config import BevMapConfig, CategoriesConfig
from ptw_risk.common.geometry.bev_grid import grid_from_ranges
from ptw_risk.common.io.mask_io import write_mask
from ptw_risk.common.io.mot_io import write_mot
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.raw_format import RECORDER_FILE
from ptw_risk.common.schemas import VISIBILITY_COLUMNS
from ptw_risk.common.tokens import sample_token, scene_token
from ptw_risk.export.actor_conversion import convert_actor, find_actor
from ptw_risk.export.bev_maps.map_layers import MapLayers
from ptw_risk.export.bev_maps.map_source import load_map_layers
from ptw_risk.export.bev_maps.rasterize_xodr import rasterize_sample
from ptw_risk.export.bev_maps.validity import class_validity, validity_raster
from ptw_risk.export.channels import face_calibrations
from ptw_risk.export.config_schema import ExportConfig
from ptw_risk.export.ego_frame import ego_pose_global, rig_pose_in_ego
from ptw_risk.export.ext_tables import agent_state as agent_table
from ptw_risk.export.ext_tables import ego_state, event, imu, lane, visibility as visibility_table
from ptw_risk.export.face_files import FaceJob, export_face
from ptw_risk.export.file_layout import bev_file_rel, bev_valid_file_rel, log_file_rel, mot_file_rel
from ptw_risk.export.mot_tracks import build_gt_tracks
from ptw_risk.export.nuscenes_tables.calibrated_sensor import build_calibrated_sensor_rows
from ptw_risk.export.nuscenes_tables.ego_pose import build_ego_pose_rows
from ptw_risk.export.nuscenes_tables.instance import build_instance_rows
from ptw_risk.export.nuscenes_tables.log import build_log_rows
from ptw_risk.export.nuscenes_tables.sample import build_sample_rows
from ptw_risk.export.nuscenes_tables.sample_annotation import build_sample_annotation_rows
from ptw_risk.export.nuscenes_tables.sample_data import build_sample_data_rows
from ptw_risk.export.nuscenes_tables.scene import build_scene_rows
from ptw_risk.export.nuscenes_tables.sensor import instance_channel
from ptw_risk.export.raw_reader import RawScene, read_raw_scene, select_sample_frames
from ptw_risk.export.scene_context import SceneContext

log = get_logger(__name__)

US_PER_S = 1e6


@dataclass(frozen=True)
class ExportDeps:
    """Configs and output root shared by every scene export."""

    cfg: ExportConfig
    categories: CategoriesConfig
    bev_map: BevMapConfig
    data_root: Path


def ego_poses(scene: RawScene, frames: list[dict]) -> list[np.ndarray]:
    """Global-from-ego pose [4, 4] of every selected frame."""
    mount = scene.meta["ego"]["mount"]
    return [ego_pose_global(convert_actor(find_actor(f, scene.ego_actor_id)), mount) for f in frames]


def actor_roles(frames: list[dict]) -> dict[int, str]:
    """Actor id -> raw role (last seen)."""
    return {int(a["id"]): str(a["role"]) for f in frames for a in f["actors"]}


def build_context(scene: RawScene, split: str, deps: ExportDeps) -> SceneContext:
    """Convert the raw scene into a SceneContext (no files written)."""
    frames = select_sample_frames(scene, deps.cfg)
    scene_tok = scene_token(scene.name)
    return SceneContext(
        scene_name=scene.name, scene_tok=scene_tok, split=split, meta=scene.meta, frames=frames,
        sample_toks=[sample_token(scene.name, int(f["frame"])) for f in frames],
        t_us=[int(round(f["t_s"] * US_PER_S)) for f in frames], poses=ego_poses(scene, frames),
        calibs=face_calibrations(scene.meta, deps.cfg),
        agent_state=agent_table.build_agent_state(scene, frames, deps.categories, deps.cfg, scene_tok),
        roles=actor_roles(frames))


def agent_tokens(ctx: SceneContext) -> dict[int, str]:
    """Actor id -> instance token of every non-ego agent."""
    agents = ctx.agent_state[~ctx.agent_state["is_ego"]].drop_duplicates("actor_id")
    return dict(zip(agents["actor_id"].astype(int), agents["instance_token"]))


def export_faces(ctx: SceneContext, deps: ExportDeps) -> None:
    """Copy face files, write ego masks; fill ctx.files and ctx.visibility."""
    tokens, vis_rows = agent_tokens(ctx), []
    for frame, sample_tok in zip(ctx.frames, ctx.sample_toks):
        for calib in ctx.calibs:
            job = FaceJob(Path(ctx.meta["_scene_dir"]), ctx.scene_name, int(frame["frame"]), sample_tok, calib)
            out = export_face(job, deps.data_root, tokens, ctx.ego_actor_id, deps.cfg)
            record_files(ctx, job, out.rgb_rel, out.inst_rel)
            vis_rows += out.visibility
    ctx.visibility = pd.DataFrame(vis_rows, columns=VISIBILITY_COLUMNS)


def record_files(ctx: SceneContext, job: FaceJob, rgb_rel: str | None, inst_rel: str | None) -> None:
    """Remember the relative paths of the exported files for sample_data."""
    if rgb_rel is not None:
        ctx.files[(job.frame, job.calib.channel)] = rgb_rel
    if inst_rel is not None:
        ctx.files[(job.frame, instance_channel(job.calib.channel))] = inst_rel


def write_bev_maps(ctx: SceneContext, layers: MapLayers | None, deps: ExportDeps) -> None:
    """Write the BEV class raster and validity raster of every sample."""
    bev = deps.bev_map
    grid = grid_from_ranges(bev.x_range_m, bev.y_range_m, bev.resolution_m)
    valid = validity_raster(class_validity(layers, bev.classes, bev.background_class), grid)
    background = np.full(grid.shape, bev.classes.index(bev.background_class), dtype=np.uint8)
    for tok, pose in zip(ctx.sample_toks, ctx.poses):
        raster = background if layers is None else rasterize_sample(
            layers, pose, grid, bev.classes, bev.background_class, deps.cfg.bev)
        write_mask(raster, deps.data_root / bev_file_rel(tok))
        write_mask(valid, deps.data_root / bev_valid_file_rel(tok))


def write_ext_tables(ctx: SceneContext, scene: RawScene, layers: MapLayers | None, deps: ExportDeps) -> None:
    """Write agent_state, ego_state, imu, visibility, lane and event partitions of the scene."""
    root, name = deps.data_root, ctx.scene_name
    agent_table.write_agent_state(ctx.agent_state, root, name)
    ego_state.write_ego_state(ego_state.build_ego_state(ctx.frames, ctx.poses, ctx.agent_state,
                                                        deps.cfg.gravity_mps2, ctx.scene_tok), root, name)
    imu.write_imu(imu.build_imu(scene.frames, ctx.scene_tok), root, name)
    visibility_table.write_visibility(ctx.visibility, root, name)
    lane.write_lanes(lane.build_lanes(ctx.agent_state, layers), root, name)
    event.write_events(event.build_events(scene, ctx.frames, ctx.scene_tok), root, name)


def write_gt_tracks(ctx: SceneContext, deps: ExportDeps) -> None:
    """Write tracks/gt/equirect/<scene>.txt (ego excluded)."""
    poses = dict(zip(ctx.sample_toks, ctx.poses))
    rig_pose = rig_pose_in_ego(ctx.meta["ego"]["mount"])
    tracks = build_gt_tracks(ctx.agent_state, poses, rig_pose, ctx.visibility, deps.categories, deps.cfg.mot)
    write_mot(tracks, deps.data_root / mot_file_rel(ctx.scene_name))


def copy_recorder_log(scene: RawScene, deps: ExportDeps) -> None:
    """Keep the CARLA recorder log for re-rendering (spec §6.1, §20)."""
    src = scene.scene_dir / RECORDER_FILE
    if src.exists():
        dst = deps.data_root / log_file_rel(scene.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def json_rows(ctx: SceneContext, cfg: ExportConfig) -> dict[str, list[dict]]:
    """The scene's rows of the per-scene nuScenes tables."""
    annotations = build_sample_annotation_rows(ctx, cfg)
    return {"log": build_log_rows(ctx), "scene": build_scene_rows(ctx),
            "sample": build_sample_rows(ctx, cfg.keyframe_every),
            "sample_data": build_sample_data_rows(ctx, cfg.keyframe_every),
            "calibrated_sensor": build_calibrated_sensor_rows(ctx), "ego_pose": build_ego_pose_rows(ctx),
            "sample_annotation": annotations, "instance": build_instance_rows(ctx, annotations)}


def export_scene(scene_dir: Path, split: str, deps: ExportDeps) -> dict[str, list[dict]]:
    """
    Export one raw scene.

    Args:
        scene_dir: raw scene folder.
        split:     split of the scene (train / val / test).
        deps:      configs and output root.

    Returns:
        Table name -> rows of this scene for the nuScenes JSON tables.
    """
    scene = read_raw_scene(scene_dir)
    scene.meta["_scene_dir"] = str(scene.scene_dir)
    ctx = build_context(scene, split, deps)
    export_faces(ctx, deps)
    layers = load_map_layers(scene.scene_dir, scene.meta["town"], deps.cfg)
    write_bev_maps(ctx, layers, deps)
    write_ext_tables(ctx, scene, layers, deps)
    write_gt_tracks(ctx, deps)
    copy_recorder_log(scene, deps)
    log.info("exported scene %s: %d samples, %d agents", scene.name, len(ctx.frames),
             ctx.agent_state["instance_token"].nunique())
    return json_rows(ctx, deps.cfg)
