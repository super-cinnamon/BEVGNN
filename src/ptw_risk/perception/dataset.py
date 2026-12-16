"""
dataset.py

Stage 1 dataset (spec §10.2, §16): 2 Hz keyframes in any format from our CARLA export,
mixed with nuScenes (original motorcycle and bicycle classes) at a configured ratio.

Both sources use nuScenes-style JSON tables (our export is devkit-compatible, spec §6.2), so
one table reader serves both; only the class map and the view provider differ:
  - CARLA: category names are already our fine classes; views come from the format's
    virtual sensors (formats/virtual_sensors.py) and the resampled images.
  - nuScenes: categories mapped by stage1.yaml `nuscenes_class_map`; views are the six
    real cameras.
A view provider is any callable sample_token -> list[ViewInput]; this keeps the dataset
independent of the image folder layout chosen by `formats/`.

Inputs : nuScenes-style tables (sample, sample_annotation, instance, category, attribute,
         ego_pose, sample_data), view providers, Stage1Config
Outputs: Stage1Sample objects; a mixed per-epoch index
Used by: train_stage1.py, train_stage1b.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch
from torch.utils.data import Dataset

from ptw_risk.common.geometry.rotations import quaternion_to_matrix, wrap_angle
from ptw_risk.common.io.json_io import read_json
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.records import BOX_DIM
from ptw_risk.perception.camera_models import CameraModel
from ptw_risk.perception.losses import DetTargets

log = get_logger(__name__)

SOURCE_CARLA = "carla"
SOURCE_NUSCENES = "nuscenes"
TABLE_NAMES = ("sample", "sample_annotation", "instance", "category", "attribute", "ego_pose", "sample_data",
               "calibrated_sensor")
OPTIONAL_TABLE_NAMES = ("scene",)  # read when present (needed by tables_for_scenes)


@dataclass
class ViewInput:
    """One view of a frame: name, view tag text, image file, camera model."""

    name: str
    tag: str
    image_path: Path
    camera: CameraModel


@dataclass
class Stage1Sample:
    """One keyframe ready for the model: views, ego-frame targets, optional map labels."""

    sample_token: str
    source: str
    views: list[ViewInput]
    targets: DetTargets
    map_labels: np.ndarray | None  # [400, 200] our map class indices, or None


class FrameSource(Protocol):
    """Anything that yields Stage1Sample objects by index."""

    name: str

    def __len__(self) -> int: ...

    def load(self, index: int) -> Stage1Sample: ...


# ----------------------------------------------------------------------------- keyframes


def select_keyframes(sample_rows: list[dict], every: int) -> list[str]:
    """
    Tokens of the 2 Hz keyframes.

    Uses the `is_keyframe` flag when present (our export, nuScenes); otherwise keeps every
    `every`-th sample of each scene in timestamp order.

    Args:
        sample_rows: nuScenes `sample` rows (token, scene_token, timestamp[, is_keyframe]).
        every: keyframe period in samples (config: keyframe_every).

    Returns:
        Keyframe sample tokens, sorted by scene then time.
    """
    rows = sorted(sample_rows, key=lambda r: (r["scene_token"], r["timestamp"]))
    if rows and "is_keyframe" in rows[0]:
        return [r["token"] for r in rows if r["is_keyframe"]]
    tokens, position, scene = [], 0, None
    for row in rows:
        position = 0 if row["scene_token"] != scene else position + 1
        scene = row["scene_token"]
        if position % every == 0:
            tokens.append(row["token"])
    return tokens


# ----------------------------------------------------------------------------- mixing


def draw_indices(num_items: int, num_draws: int, rng: np.random.Generator) -> np.ndarray:
    """
    `num_draws` indices into `num_items`, without repetition until every item was used once
    (concatenated permutations).
    """
    if num_items == 0 or num_draws == 0:
        return np.zeros(0, dtype=int)
    reps = -(-num_draws // num_items)
    return np.concatenate([rng.permutation(num_items) for _ in range(reps)])[:num_draws]


def mixed_epoch_index(num_carla: int, num_nuscenes: int, nuscenes_ratio: float, epoch_size: int,
                      rng: np.random.Generator) -> list[tuple[str, int]]:
    """
    The (source, index) list of one epoch, shuffled.

    Args:
        num_carla, num_nuscenes: items per source.
        nuscenes_ratio: fraction of the epoch drawn from nuScenes (0 when it has no items).
        epoch_size: total draws.
        rng: NumPy generator (seeded per epoch).

    Returns:
        List of length epoch_size of ("carla" | "nuscenes", index).
    """
    n_nusc = int(round(nuscenes_ratio * epoch_size)) if num_nuscenes > 0 else 0
    n_carla = epoch_size - n_nusc if num_carla > 0 else 0
    items = [(SOURCE_CARLA, int(i)) for i in draw_indices(num_carla, n_carla, rng)]
    items += [(SOURCE_NUSCENES, int(i)) for i in draw_indices(num_nuscenes, n_nusc, rng)]
    order = rng.permutation(len(items))
    return [items[i] for i in order]


class Stage1Dataset(Dataset):
    """
    Torch dataset over a CARLA source and an optional nuScenes source, mixed per epoch.

    Call `set_epoch(e)` before each epoch to redraw the mixture (seed + e).
    """

    def __init__(self, carla: FrameSource, nuscenes: FrameSource | None, nuscenes_ratio: float,
                 epoch_size: int, seed: int) -> None:
        self.sources = {SOURCE_CARLA: carla}
        if nuscenes is not None:
            self.sources[SOURCE_NUSCENES] = nuscenes
        self.nuscenes_ratio = nuscenes_ratio
        self.epoch_size = epoch_size
        self.seed = seed
        self.index: list[tuple[str, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Redraw the (source, index) list for `epoch`."""
        rng = np.random.default_rng(self.seed + epoch)
        num_nusc = len(self.sources[SOURCE_NUSCENES]) if SOURCE_NUSCENES in self.sources else 0
        self.index = mixed_epoch_index(len(self.sources[SOURCE_CARLA]), num_nusc, self.nuscenes_ratio,
                                       self.epoch_size, rng)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> Stage1Sample:
        source, index = self.index[item]
        return self.sources[source].load(index)


# ----------------------------------------------------------------------------- tables


def load_tables(table_dir: Path) -> dict[str, dict[str, dict]]:
    """
    Read nuScenes-style JSON tables, indexed by token.

    Args:
        table_dir: folder with <name>.json for every name in TABLE_NAMES.

    Returns:
        name -> token -> row.
    """
    names = TABLE_NAMES + tuple(n for n in OPTIONAL_TABLE_NAMES if (Path(table_dir) / f"{n}.json").exists())
    return {name: {row["token"]: row for row in read_json(Path(table_dir) / f"{name}.json")} for name in names}


def tables_for_scenes(tables: dict[str, dict[str, dict]], scene_names: set[str]) -> dict[str, dict[str, dict]]:
    """
    Copy of `tables` whose `sample` table keeps only samples of the named scenes.

    Keyframes are drawn from `sample` (TableSource), so this restricts training to those
    scenes; the other tables are only looked up by token and stay whole.
    """
    if "scene" not in tables:
        raise KeyError("tables_for_scenes needs the scene table (scene.json)")
    keep = {token for token, row in tables["scene"].items() if row["name"] in scene_names}
    samples = {token: row for token, row in tables["sample"].items() if row["scene_token"] in keep}
    return {**tables, "sample": samples}


def annotations_by_sample(annotations: dict[str, dict]) -> dict[str, list[dict]]:
    """Group sample_annotation rows by sample_token."""
    grouped: dict[str, list[dict]] = {}
    for row in annotations.values():
        grouped.setdefault(row["sample_token"], []).append(row)
    return grouped


def yaw_of_quaternion(quat_wxyz: list[float]) -> float:
    """Heading (radians) of a (w, x, y, z) rotation, about +z."""
    rot = quaternion_to_matrix(np.asarray(quat_wxyz, dtype=float))
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def annotation_to_ego_box(ann: dict, ego_pose: dict) -> np.ndarray:
    """
    One nuScenes-style annotation as our box in the ego frame.

    Args:
        ann: sample_annotation row: translation [3] (global, box centre), size [w, l, h],
             rotation (w, x, y, z), optional velocity [2 or 3] (global, m/s).
        ego_pose: ego_pose row: translation [3], rotation (w, x, y, z).

    Returns:
        [10] our layout (common/records.py), ego frame.
    """
    r_ego = quaternion_to_matrix(np.asarray(ego_pose["rotation"], dtype=float))
    centre = r_ego.T @ (np.asarray(ann["translation"], dtype=float) - np.asarray(ego_pose["translation"], dtype=float))
    yaw = float(wrap_angle(yaw_of_quaternion(ann["rotation"]) - yaw_of_quaternion(ego_pose["rotation"])))
    velocity = np.zeros(3)
    velocity[: len(ann.get("velocity", []))] = np.nan_to_num(np.asarray(ann.get("velocity", []), dtype=float))
    velocity_ego = r_ego.T @ velocity
    width, length, height = ann["size"]
    return np.array([*centre, width, length, height, np.sin(yaw), np.cos(yaw), velocity_ego[0], velocity_ego[1]])


@dataclass(frozen=True)
class TargetVocab:
    """Class and attribute vocabularies used to encode targets."""

    category_to_class: dict[str, int]   # table category name -> fine class index
    attribute_names: list[str]          # attribute order of the class head


def visible_enough(ann: dict, instance: dict, min_visible_px: int) -> bool:
    """False for a non-ego annotation whose `visible_px` (when present) is below min_visible_px."""
    px = ann.get("visible_px")
    return px is None or instance.get("is_ego", False) or px >= min_visible_px


def build_targets(anns: list[dict], ego_pose: dict, tables: dict[str, dict[str, dict]],
                  vocab: TargetVocab, min_visible_px: int = 0) -> DetTargets:
    """
    Ego-frame DetTargets of one sample; annotations of unmapped categories are skipped, and so
    are fully occluded ones (`visible_px` below min_visible_px; rows without it are kept).

    `is_ego` comes from the instance row (our export marks the ego; nuScenes has none).
    """
    boxes, labels, attrs, is_ego = [], [], [], []
    for ann in anns:
        instance = tables["instance"][ann["instance_token"]]
        category = tables["category"][instance["category_token"]]["name"]
        if category not in vocab.category_to_class or not visible_enough(ann, instance, min_visible_px):
            continue
        boxes.append(annotation_to_ego_box(ann, ego_pose))
        labels.append(vocab.category_to_class[category])
        names = {tables["attribute"][t]["name"] for t in ann.get("attribute_tokens", [])}
        attrs.append([float(n in names) for n in vocab.attribute_names])
        is_ego.append(bool(instance.get("is_ego", False)))
    return DetTargets(
        boxes=torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, BOX_DIM)),
        labels=torch.as_tensor(labels, dtype=torch.long),
        attrs=torch.as_tensor(np.asarray(attrs, dtype=np.float32).reshape(-1, len(vocab.attribute_names))),
        is_ego=torch.as_tensor(is_ego, dtype=torch.bool),
    )


class TableSource:
    """
    FrameSource over nuScenes-style tables (our CARLA export or nuScenes itself).

    Args:
        name: "carla" or "nuscenes".
        tables: loaded tables (`load_tables`).
        vocab: class / attribute vocabularies.
        view_provider: sample_token -> list[ViewInput] (format-specific).
        map_provider: optional sample_token -> [400, 200] map labels (None when absent).
        keyframe_every: fallback keyframe period when tables have no is_keyframe flag.
        min_visible_px: drop GT boxes with fewer visible pixels (0 keeps all; see build_targets).
    """

    def __init__(self, name: str, tables: dict[str, dict[str, dict]], vocab: TargetVocab,
                 view_provider: Callable[[str], list[ViewInput]],
                 map_provider: Callable[[str], np.ndarray | None] | None, keyframe_every: int,
                 min_visible_px: int = 0) -> None:
        self.name = name
        self.tables = tables
        self.vocab = vocab
        self.view_provider = view_provider
        self.map_provider = map_provider
        self.tokens = select_keyframes(list(self.tables["sample"].values()), keyframe_every)
        self.anns = annotations_by_sample(self.tables["sample_annotation"])
        self.min_visible_px = min_visible_px
        self.ego_pose_token = {r["sample_token"]: r["ego_pose_token"] for r in self.tables["sample_data"].values()}
        log.info("%s source: %d keyframes", name, len(self.tokens))

    def __len__(self) -> int:
        return len(self.tokens)

    def load(self, index: int) -> Stage1Sample:
        """Views, ego-frame targets and map labels of the index-th keyframe."""
        token = self.tokens[index]
        ego_pose = self.tables["ego_pose"][self.ego_pose_token[token]]
        targets = build_targets(self.anns.get(token, []), ego_pose, self.tables, self.vocab,
                                self.min_visible_px)
        map_labels = self.map_provider(token) if self.map_provider is not None else None
        return Stage1Sample(token, self.name, self.view_provider(token), targets, map_labels)
