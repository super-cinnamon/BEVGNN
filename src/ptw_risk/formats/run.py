"""
run.py

File-level driver of the format adapter (scripts/make_formats.py): reads the cube folders
of the dataset (spec §6.1 samples/CUBE_*, INST_*, EGO_*), writes every requested format
and condition, and the `virtual_sensor` rows.

Input file names follow the dataset layout (export/file_layout.py):
samples/<PREFIX>_<FACE>/<scene>__<PREFIX>_<FACE>__<frame>.<ext>. The front RGB file
(CUBE_F) names the frame; the other faces and prefixes are found by swapping the channel.

Output layout: <out_dir>/<format>/<condition>/<PREFIX>_<VIEW>/<CUBE_F file stem>.<ext>, with
PREFIX = IMG (RGB, bilinear), INST (instance PNG, nearest), EGO (ego mask, nearest);
plus <out_dir>/<format>/<condition>/virtual_sensor.parquet.

Inputs : sample folder, format names, conditions, configs/formats/*.yaml
Outputs: image / mask files, virtual_sensor tables, pixel-density warnings in the log
Used by: scripts/make_formats.py
"""
from __future__ import annotations

from pathlib import Path

from ptw_risk.common.io.image_io import read_image, write_image
from ptw_risk.common.io.mask_io import read_mask, write_mask
from ptw_risk.common.io.parquet_io import write_table
from ptw_risk.common.logging_utils import get_logger
from ptw_risk.common.raw_format import CUBE_FACES
from ptw_risk.formats.build_format import plan_views_from_cube, resample_views
from ptw_risk.formats.config_schema import CubeSourceConfig
from ptw_risk.formats.pixel_density import check_views_density, cube_px_per_rad
from ptw_risk.formats.resample import IMAGE, MASK, SamplingMap
from ptw_risk.formats.virtual_sensors import load_views, virtual_sensor_rows

log = get_logger(__name__)

# Source folder prefix -> (output prefix, resampling kind).
SOURCE_KINDS = {"CUBE": ("IMG", IMAGE), "INST": ("INST", MASK), "EGO": ("EGO", MASK)}

# Channel that names a frame (its folder lists the frames).
FRAME_CHANNEL = "CUBE_F"


def frame_names(samples_dir: Path) -> list[str]:
    """File names present in the front-face RGB folder (one per frame)."""
    return sorted(p.name for p in (samples_dir / FRAME_CHANNEL).iterdir())


def face_file_stem(frame_stem: str, channel: str) -> str:
    """
    Stem of the file of `channel` for the frame named by its CUBE_F file stem.

    Example:
        >>> face_file_stem("s01__CUBE_F__000003", "INST_L")
        's01__INST_L__000003'
    """
    return frame_stem.replace(f"__{FRAME_CHANNEL}__", f"__{channel}__")


def read_faces(samples_dir: Path, prefix: str, file_name: str, kind: str) -> dict | None:
    """Read the six faces of one frame for one source prefix; None if any face is missing."""
    stem = Path(file_name).stem
    faces = {}
    for face in CUBE_FACES:
        channel = f"{prefix}_{face}"
        matches = sorted((samples_dir / channel).glob(f"{face_file_stem(stem, channel)}.*"))
        if not matches:
            return None
        faces[face] = read_image(matches[0]) if kind == IMAGE else read_mask(matches[0])
    return faces


def write_views(images: dict, out_dir: Path, out_prefix: str, file_stem: str, kind: str) -> None:
    """Write one frame's resampled views (JPEG for RGB, PNG for masks)."""
    for view, array in images.items():
        folder = out_dir / f"{out_prefix}_{view.upper()}"
        if kind == IMAGE:
            write_image(array, folder / f"{file_stem}.jpg")
        else:
            write_mask(array, folder / f"{file_stem}.png")


def convert_frame(samples_dir: Path, file_name: str, plans: dict[str, SamplingMap], out_dir: Path) -> None:
    """Resample every available source kind (RGB, instance, ego) of one frame."""
    for prefix, (out_prefix, kind) in SOURCE_KINDS.items():
        faces = read_faces(samples_dir, prefix, file_name, kind)
        if faces is None:
            # RGB must be complete; instance and ego masks are optional (e.g. real data).
            log_level = log.warning if prefix == "CUBE" else log.debug
            log_level("%s: incomplete %s faces, skipped", file_name, prefix)
        else:
            write_views(resample_views(faces, plans, kind), out_dir, out_prefix, Path(file_name).stem, kind)


def run_make_formats(samples_dir: Path, out_dir: Path, format_names: list[str], conditions: list[str],
                     cube: CubeSourceConfig) -> None:
    """
    Convert every frame of `samples_dir` into every format x condition.

    Args:
        samples_dir:  folder with CUBE_*, INST_*, EGO_* sub-folders.
        out_dir:      output root.
        format_names: e.g. ["nuscenes6", "equirect"].
        conditions:   e.g. ["budget", "native"].
        cube:         cube source config.
    """
    names = frame_names(Path(samples_dir))
    for format_name in format_names:
        for condition in conditions:
            views = load_views(format_name, condition)
            check_views_density(views, cube_px_per_rad(cube), cube.upsample_warn_ratio)
            target = Path(out_dir) / format_name / condition
            write_table(virtual_sensor_rows(views), target / "virtual_sensor.parquet")
            plans = plan_views_from_cube(views, cube)
            for file_name in names:
                convert_frame(Path(samples_dir), file_name, plans, target)
            log.info("%s/%s: %d frames written to %s", format_name, condition, len(names), target)
