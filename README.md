# BEVGNN: PTW 360° risk pipeline

Risk estimation around a powered two-wheeler (PTW) from a 360° camera: CARLA data
generation, dataset export, Qwen-Drive perception, 360° tracking, scene graphs and a GNN
risk model. The full specification is in [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md):
read sections 1–3 (coding standards, layout, configuration) before changing code.

## Install

```bash
conda env create -f envs/main.yml
```

```bash
pip install -e ".[dev]"
```

The 360° tracker runs in its own environment (`envs/tracker.yml`). The official Qwen-Drive
and 360_object_tracking code go in `external/` as git submodules (see `external/README.md`).

## Run the tests

```bash
pytest -q
```

Tests run on CPU and do not need CARLA, the Qwen-Drive weights or the tracker.

## Pipeline

Every step is a thin script in `scripts/` that reads YAML from `configs/` and calls the
library in `src/ptw_risk/`. Paths come only from `configs/paths.yaml`.

| Step | Script | Library | Spec |
|---|---|---|---|
| Generate scenes (pass 1 simulate, pass 2 render) | `scripts/generate.py` | `generation/` | §5 |
| Export dataset tables and files | `scripts/export.py` | `export/` | §6 |
| Derive labels (actions, pair risk) | `scripts/derive_labels.py` | `labels/` | §7 |
| Audit the dataset | `scripts/audit.py` | `audit/` | §8 |
| Build input formats (equirect, nuscenes6, cube4, wide4) | `scripts/make_formats.py` | `formats/` | §9 |
| Stage 1: perception training | `scripts/train_perception.py` | `perception/` | §10, §16 |
| 360° tracking, YOLO fine-tuning | `scripts/run_tracker.py`, `scripts/finetune_yolo.py` | `tracking/` | §11 |
| Stage 2: caches and graphs | `scripts/build_cache.py` | `matching/`, `graphs/`, `caching/` | §12–14 |
| Stage 3: GNN risk training | `scripts/train_risk.py` | `model/`, `training/` | §15–16 |
| Evaluation and benchmark | `scripts/evaluate.py` | `evaluation/` | §17 |
| Real 2RLS GoPro data | `scripts/ingest_real.py` | `real_data/` | §18 |

Run any script with `--help` for its arguments.

## Layout

```
configs/        all editable parameters, one YAML file per subject
envs/           conda environments (main, tracker)
external/       third-party code as git submodules, unmodified
patches/        minimal patches to external code, one file per change
scripts/        thin command-line entry points, one per task
src/ptw_risk/   library: common/ helpers + one folder per task
tests/          mirrors src/ptw_risk/
```

## Conventions

Right-handed frames everywhere outside `generation/` (CARLA's left-handed frame is converted
only in `common/geometry/carla_frames.py`). Ego frame: x forward, y left, z up, level.
Units: metres, seconds, radians, m/s; timestamps in microseconds. Details in spec §4.

## Status and open items

All task folders of the spec are implemented and unit-tested on CPU (`pytest -q`). Nothing
has yet run against a CARLA server, the Qwen-Drive weights, the 360 tracker environment or
real GoPro footage. Every assumption that must be checked against external code or data
(spec §22) is marked in the code with `VERIFY (spec §22)`; list them with:

```bash
grep -rn "VERIFY" src configs
```

Notable points:

- Extension tables are partitioned by scene: `<data_root>/ext/<table>/<scene>.parquet`
  (`common/io/ext_store.py`).
- The released Qwen-Drive detection layer has 7 classes and no motorcycle class; the new
  class layer initialises motorcycle and scooter from the bicycle row. The official repo
  ships inference code only, so `perception/losses.py` implements the losses of the report.
- The 360_object_tracking code reads videos and writes no MOT file;
  `tracking/tracker_entry.py` runs inside the tracker environment and writes MOT files.
- The reference scene of spec §21 is in `tests/fixtures/reference_scene.py`. The
  "You = [0.94, 0.56]" message-passing toy example is not reproduced (its setup is not in
  the spec); a hand-computed one-layer example replaces it.
- `query_dim: 256` (graph features, Stage 3 `query_slice`) is a placeholder until checked
  against the released decoder.
