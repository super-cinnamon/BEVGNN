"""
run_stage1.py

Top-level Stage 1 / 1b entry (spec §16): assembles configs, data sources, model and loss
context for one format, then calls train_stage1 / train_stage1b. This is the single
library function behind scripts/train_perception.py.

Inputs : stage ("1" | "1b"), format name, run directory
Outputs: checkpoints and run_config.yaml in the run directory; the last Stage 1 checkpoint is
         also copied to stage1_checkpoint_path (weights_root), where later stages load it
Used by: scripts/train_perception.py
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from ptw_risk.common.config import PathsConfig, load_paths, write_run_config
from ptw_risk.common.dataset_config import (
    CategoriesConfig,
    load_bev_map,
    load_categories,
)
from ptw_risk.common.experiment_log import WandbConfig, start_wandb
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.seeding import seed_everything
from ptw_risk.perception.config_schema import (
    QwenDriveConfig,
    Stage1Config,
    load_qwen_drive_config,
    load_stage1_config,
    load_stage1b_config,
)
from ptw_risk.perception.dataset import (
    SOURCE_CARLA,
    SOURCE_NUSCENES,
    Stage1Dataset,
    TableSource,
    TargetVocab,
    load_tables,
    tables_for_scenes,
)
from ptw_risk.perception.format_views import (
    make_carla_view_provider,
    make_map_provider,
    make_nuscenes_view_provider,
)
from ptw_risk.perception.map_layout import official_to_ours_class_order
from ptw_risk.perception.train_stage1 import MAP_IGNORE_INDEX, LossContext, train_stage1
from ptw_risk.training.graph_dataset import split_scenes

log = get_logger(__name__)

NUSCENES_KEYFRAME_EVERY = 1  # nuScenes samples are already the 2 Hz keyframes


def carla_vocab(categories: CategoriesConfig, qcfg: QwenDriveConfig) -> TargetVocab:
    """Our export's category names are the fine class names."""
    return TargetVocab({name: i for i, name in enumerate(categories.names())}, list(qcfg.attribute_names))


def nuscenes_vocab(categories: CategoriesConfig, qcfg: QwenDriveConfig, s1cfg: Stage1Config) -> TargetVocab:
    """nuScenes category names mapped to fine classes (stage1.yaml nuscenes_class_map)."""
    return TargetVocab({cat: categories.index_of(fine) for cat, fine in s1cfg.nuscenes_class_map.items()},
                       list(qcfg.attribute_names))


def build_sources(paths: PathsConfig, qcfg: QwenDriveConfig, s1cfg: Stage1Config, views: list) -> tuple:
    """The CARLA source of the format and, when its tables exist, the nuScenes source."""
    categories, layout = load_categories(), qcfg.data
    # Train-split scenes only: validation and test scenes must stay unseen (s1cfg.splits_file).
    train_scenes = set(split_scenes(Path(paths.data_root) / s1cfg.splits_file, "train"))
    carla_tables = tables_for_scenes(load_tables(Path(paths.data_root) / layout.carla_tables_subdir), train_scenes)
    carla = TableSource(SOURCE_CARLA, carla_tables, carla_vocab(categories, qcfg),
                        make_carla_view_provider(carla_tables, views, paths.data_root, layout,
                                                 qcfg.processor_max_pixels),
                        make_map_provider(paths.data_root, layout, MAP_IGNORE_INDEX), s1cfg.keyframe_every,
                        layout.gt_min_visible_px)
    nusc_dir = Path(paths.nuscenes_root) / layout.nuscenes_tables_subdir
    if not nusc_dir.exists():
        log.warning("nuScenes tables not found at %s: training on CARLA only", nusc_dir)
        return carla, None
    nusc_tables = load_tables(nusc_dir)
    model_size = (qcfg.input_width_px, qcfg.input_height_px)
    nusc = TableSource(SOURCE_NUSCENES, nusc_tables, nuscenes_vocab(categories, qcfg, s1cfg),
                       make_nuscenes_view_provider(nusc_tables, paths.nuscenes_root, layout, model_size), None,
                       NUSCENES_KEYFRAME_EVERY)
    return carla, nusc


def build_loss_context(qcfg: QwenDriveConfig, s1cfg: Stage1Config) -> LossContext:
    """Class count, map channel order and loss weights."""
    channel_index = official_to_ours_class_order(qcfg.official_map_classes, load_bev_map().classes,
                                                 qcfg.map_class_to_ours)
    return LossContext(len(load_categories().names()), channel_index, s1cfg.loss)


def run_perception_training(stage: str, format_name: str, run_dir: Path,
                            stage1_config: str = "perception/stage1.yaml", init_from: Path | None = None,
                            wandb_cfg: WandbConfig | None = None, viz_frames: int = 60,
                            publish: bool = True, resume: bool = True) -> Path:
    """
    Train Stage 1 (or 1b) for one format.

    Args:
        stage: "1" or "1b".
        format_name: nuscenes6 | cube4 | wide4 | equirect.
        run_dir: output directory (checkpoints, run_config.yaml).
        stage1_config: Stage 1 config path, relative to configs/.
        init_from: optional Stage 1 checkpoint to start from (model weights only; the
                   optimiser and epoch count start fresh). Stage 1 only.
        wandb_cfg: wandb settings; None disables tracking. Stage 1 only.
        viz_frames: keyframes of the config's viz_split scored at the start and after every
                    epoch, with metrics, curves and drawn frames logged in the same wandb run (0: off).
        publish: put the last checkpoint at stage1_checkpoint_path, where Stage 2 reads it by
                 default (False for cross-validation folds, whose checkpoints stay in run_dir).
        resume: continue from run_dir/stage1_last.pt when it exists (next epoch, same optimiser
                state, same wandb run); init_from is then ignored. False starts from scratch.

    Returns:
        Path of the last checkpoint.
    """
    from ptw_risk.formats.virtual_sensors import load_views
    from ptw_risk.perception.load_model import load_perception

    paths, qcfg, s1cfg = load_paths(), load_qwen_drive_config(), load_stage1_config(stage1_config)
    seed_everything(s1cfg.seed)
    views = load_views(format_name, qcfg.data.condition)
    carla, nusc = build_sources(paths, qcfg, s1cfg, views)
    dataset = Stage1Dataset(carla, nusc, s1cfg.nuscenes_ratio, s1cfg.epoch_size, s1cfg.seed)
    bundle = load_perception(paths, qcfg, load_categories().names(), (views[0].width_px, views[0].height_px))
    ctx = build_loss_context(qcfg, s1cfg)
    if stage == "1":
        from ptw_risk.training.checkpoints import load_checkpoint

        resuming = resume and (Path(run_dir) / "stage1_last.pt").exists()
        if init_from is not None and not resuming:
            load_checkpoint(init_from, bundle.model)
        elif init_from is not None:
            log.info("resuming %s: --init-from %s ignored", run_dir, init_from)
        configs = {"qwen_drive": qcfg, "stage1": s1cfg, "format": format_name,
                   "init_from": str(init_from) if init_from else None}
        write_run_config(configs, run_dir)
        resume_id = previous_wandb_id(Path(run_dir)) if resuming else None
        sink = start_wandb(wandb_cfg, f"stage1_{format_name}_{Path(stage1_config).stem}", configs,
                           run_dir, resume_id=resume_id) if wandb_cfg else None
        try:
            make_viz = None
            if viz_frames > 0:
                from ptw_risk.perception.viz_logger import TrainingViz, VizSettings

                settings = VizSettings(format=format_name, config=stage1_config, split=s1cfg.viz_split,
                                       frames=viz_frames, splits_file=s1cfg.splits_file)
                make_viz = lambda tap: TrainingViz(settings, bundle, tap)
            last = train_stage1(bundle, dataset, qcfg, s1cfg, ctx, run_dir, sink=sink, make_viz=make_viz,
                                resume=resuming)
        finally:
            if sink is not None:
                sink.finish()
        return publish_checkpoint(last, stage1_checkpoint_path(paths, qcfg, format_name)) if publish else last
    from ptw_risk.perception.train_stage1b import train_stage1b
    from ptw_risk.training.checkpoints import load_checkpoint

    s1bcfg = load_stage1b_config()
    load_checkpoint(stage1_checkpoint_path(paths, qcfg, format_name), bundle.model)
    write_run_config({"qwen_drive": qcfg, "stage1b": s1bcfg, "format": format_name}, run_dir)
    return train_stage1b(bundle, dataset, qcfg, s1bcfg, ctx, run_dir)


STAGE1_CHECKPOINT_ENV = "PTW_STAGE1_CHECKPOINT"


def previous_wandb_id(run_dir: Path) -> str | None:
    """Id of the run's last wandb run (run_dir/wandb/latest-run -> run-<time>-<id>), None if none."""
    latest = run_dir / "wandb" / "latest-run"
    if not latest.exists():
        return None
    return Path(os.readlink(latest)).name.rsplit("-", 1)[-1] if latest.is_symlink() else None


def publish_checkpoint(source: Path, target: Path) -> Path:
    """
    Put the last checkpoint of a run at the kept location that later stages load
    (Stage 1b and Stage 2 read stage1_checkpoint_path). Returns the kept path.

    A hard link when both are on one filesystem (checkpoints are ~9.5 GB), else a copy.
    An existing kept checkpoint is replaced (unlinked, so files it is linked to are kept).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    log.info("kept Stage 1 checkpoint %s -> %s", source, target)
    return target


def stage1_checkpoint_path(paths: PathsConfig, qcfg: QwenDriveConfig, format_name: str) -> Path:
    """
    Where the kept Stage 1 checkpoint of a format lives (under paths.weights_root), unless the
    environment variable PTW_STAGE1_CHECKPOINT names another one (Stage 2 of a cross-validation
    fold, scripts/shell/stage2.sh --checkpoint).
    """
    override = os.environ.get(STAGE1_CHECKPOINT_ENV)
    if override:
        return Path(override)
    rel = qcfg.data.stage1_checkpoint.format(format=format_name, condition=qcfg.data.condition)
    return Path(paths.weights_root) / rel
