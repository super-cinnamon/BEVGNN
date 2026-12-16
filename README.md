# BEVGNN: PTW 360° risk pipeline

Risk estimation around a powered two-wheeler (PTW) from a 360° camera: dataset export and
labels, Qwen-Drive perception, 360° tracking, scene graphs and a GNN risk model. CARLA data
generation happens outside this project; this repository starts from the generated data
(see [Dataset schema](#dataset-schema)). The full specification is in [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md):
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

Run any script with `--help` for its arguments. CARLA generation (§5) is done separately;
`generation/` and `scripts/generate.py` are kept only as a reference for the raw format.

## Shell scripts (quick start)

`scripts/shell/` wraps the steps below for a Linux machine with NVIDIA GPUs and
[uv](https://docs.astral.sh/uv/) (no conda needed). Each script has `--help`.

| Script | What it does |
|---|---|
| `setup.sh` | Submodules, `.venv` (main, Python 3.12) and `.venv-tracker` (Python 3.10, detectron2), tracker checkpoints, Qwen-Drive weights, CUDA ops build, tests. Safe to re-run. |
| `prep_dataset.sh` | Import (nucarla) → export → labels → audit → formats → `scenario_types.json`, with a per-type split table. |
| `stage1.sh` | Stage 1 perception training; publishes the checkpoint Stage 2 loads. |
| `stage2.sh` | Stage 2 caches and graphs for all scenes, split over GPUs, skipping scenes already built (`--oracle` for ground-truth graphs). |
| `stage3.sh` | Stage 3 GNN training, optionally followed by the benchmark. |
| `evaluate.sh` | Benchmark report. |

```bash
scripts/shell/setup.sh
scripts/shell/prep_dataset.sh --source <nucarla>/data/v11 --splits <dataset>/splits.json
scripts/shell/stage1.sh --config perception/stage1.yaml --gpu 0
scripts/shell/stage2.sh --model-version stage1_v1 --gpus "0 1" \
    --builder graph/builder_ego.yaml --features graph/features_ego.yaml
scripts/shell/stage3.sh --config training/stage3.yaml --heads model/heads_prior_all.yaml \
    --benchmark eval/benchmark.yaml
```

The CUDA build settings (`CUDA_HOME`, `CC`/`CXX`, `TORCH_CUDA_ARCH_LIST`) are set in
`scripts/shell/common.sh` and can be overridden from the environment. Logs go to
`runs/logs/`. The wandb key is read from `WANDB_TOKEN` in `.env`.

## Running the pipeline

The steps below run every stage on your own data, in order. Each step reads what the previous
one wrote, at the paths of `configs/paths.yaml`. For a first test, follow
[Small end-to-end run](#small-end-to-end-run), which uses the same steps on a few scenes.

### 0. One-time setup

1. Install the main environment (see [Install](#install)).
2. Add the official code (commands in `external/README.md`), with the tracker's own
   submodules:

   ```bash
   git submodule update --init --recursive
   ```

3. Create the tracker environment. The tracker's re-identification checkpoint
   (`reid_checkpoint` in `configs/tracking/tracker.yaml`) is downloaded as described in the
   360_object_tracking README.

   ```bash
   conda env create -f envs/tracker.yml
   ```

4. Download the released Qwen-Drive-1.0 weights into `weights/qwen_drive_1.0` (or change
   `qwen_drive_checkpoint` in `configs/paths.yaml`). Perception needs a GPU (`device: cuda` in
   `configs/perception/qwen_drive.yaml`).
5. Edit `configs/paths.yaml`: `raw_root` (your generated scenes), `data_root` (where the
   dataset is written), and `nuscenes_root` if you train Stage 1 with the nuScenes mix.

### 1. Export the generated scenes

Put the generator output in `<raw_root>/<scene_name>/` as described in
[Raw generator output](#raw-generator-output-raw_rootscene_name), with the OpenDRIVE maps in
`<raw_root>/maps/<town>.xodr`. Then:

```bash
python scripts/export.py
```

Add `--scenes scene_0001 scene_0002` to export only some scenes. This writes the dataset in
`<data_root>` ([Exported dataset](#exported-dataset-data_root)), including `splits.json`.
If your data is already in the exported layout, skip this step.

### 2. Derive labels

```bash
python scripts/derive_labels.py
```

Writes the `action` and `pair_label` tables (`ext/action/`, `ext/pair_label/`).

### 3. Audit the dataset

```bash
python scripts/audit.py
```

Read `runs/audit/table.md`. Fix every `blocker` and `fail` before going further: this is
where wrong frame conventions, swapped cube channels, missing ego masks or empty labels
show up.

### 4. Build the input formats

```bash
python scripts/make_formats.py --formats equirect nuscenes6 cube4 wide4
```

Writes `<data_root>/formats/<format>/<condition>/IMG_<VIEW>/` (plus instance and ego masks).
The equirect format is always needed: the tracker reads it whatever format perception uses.

### 5. Tracker detector (optional)

```bash
python scripts/finetune_yolo.py
```

Fine-tunes YOLO with the `ego_rider` and `ego_vehicle` classes. To skip it and use the
tracker's original detector, set `use_finetuned_detector: false` in
`configs/tracking/tracker.yaml`.

### 6. Stage 1: perception training (one run per format, GPU)

```bash
python scripts/train_perception.py --format equirect
```

Writes checkpoints to `runs/perception/stage1/<format>/` and copies the last one to
`weights/perception/<format>/budget/stage1_last.pt`, which Stage 2 loads. Settings are in
`configs/perception/stage1.yaml`. Without nuScenes tables at `<nuscenes_root>/v1.0-trainval`,
it trains on CARLA only and logs a warning.

### 7. Stage 2: perception, tracking, matching and graph caches

```bash
python scripts/build_cache.py --format equirect --scenes scene_0001 scene_0002
```

List every scene of the train, val and test splits. For each scene this runs the frozen
perception model and the tracker (in its own environment), matches detections to tracks and
ground truth, and writes one graph file per edge rule to
`<graph_root>/<format>/stage1_v1/<rule>/<scene>.pt`. It logs the graph recall of risky
pairs, which should be about 100%. To run the tracker alone on a scene:

```bash
python scripts/run_tracker.py --scene scene_0001
```

### 8. Stage 3: train the GNN risk model

```bash
python scripts/train_risk.py --config training/stage3.yaml
```

Trains on the `train` scenes of `splits.json`, with early stopping on `val`, and writes
`runs/<run_name>/best.pt`. The format, edge rule, ablations and data fraction are set in the
config: copy it once per experiment and give each copy its own `run_name`.

### 9. Evaluate

```bash
python scripts/evaluate.py --benchmark eval/benchmark.yaml
```

Scores the `test` scenes with each run listed in the benchmark config and writes
`runs/benchmark/report.md` and CSV tables. An optional `<data_root>/scenario_types.json`
(`{scene name: scenario type}`) adds per-scenario results.

### Small end-to-end run

This checks that every stage runs on your data before any long training. It uses one format
(equirect), skips Stage 1 and the YOLO fine-tuning, and trains Stage 3 for a few epochs, so
the metrics mean nothing. Use about 5–10 scenes.

1. Do the [one-time setup](#0-one-time-setup).
2. Export, label and audit a few scenes, then build the equirect format only:

   ```bash
   python scripts/export.py --scenes scene_0001 scene_0002 scene_0003 scene_0004 scene_0005
   ```

   ```bash
   python scripts/derive_labels.py
   ```

   ```bash
   python scripts/audit.py
   ```

   ```bash
   python scripts/make_formats.py --formats equirect --conditions budget
   ```

3. Check `<data_root>/splits.json`. With only a few scenes, the automatic split can leave
   `val` or `test` empty (`test` holds only the held-out towns and weathers of
   `configs/dataset/splits.yaml`). If so, edit it by hand so each split has at least one
   scene:

   ```json
   {"train": ["scene_0001", "scene_0002", "scene_0003"], "val": ["scene_0004"], "test": ["scene_0005"]}
   ```

4. Allow Stage 2 to run without a Stage 1 checkpoint: in `configs/perception/qwen_drive.yaml`
   set `allow_missing_stage1: true` (under `data:`). The model then runs zero-shot and logs
   a warning. In `configs/tracking/tracker.yaml` set `use_finetuned_detector: false`.
5. Build the caches for all the scenes:

   ```bash
   python scripts/build_cache.py --format equirect --scenes scene_0001 scene_0002 scene_0003 scene_0004 scene_0005
   ```

6. Train and evaluate with the smoke configs (5 epochs, one benchmark entry):

   ```bash
   python scripts/train_risk.py --config smoke/stage3.yaml
   ```

   ```bash
   python scripts/evaluate.py --benchmark smoke/benchmark.yaml
   ```

7. Check the outputs:
   - `runs/audit/table.md`: no blockers.
   - The `build_cache` log: graph recall of risky pairs per scene and edge rule.
   - `runs/stage3_smoke/history.json`: the training loss goes down.
   - `runs/benchmark_smoke/report.md`: the report is written.
8. Set `allow_missing_stage1` back to `false` before real runs.

Each step logs to the console; add `--log-level DEBUG` for more detail.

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

## Dataset schema

The pipeline reads the CARLA output in two forms: the **raw per-scene output** of the
generator (input of `scripts/export.py`), and the **exported dataset** that every later step
reads. Paths come from `configs/paths.yaml` (`raw_root`, `data_root`).

### Raw generator output (`<raw_root>/<scene_name>/`)

Everything here is in CARLA's native left-handed convention (metres, degrees). The export
converts it with `common/geometry/carla_frames.py`. Defined in `src/ptw_risk/common/raw_format.py`.

| File | Content |
|---|---|
| `scene_meta.json` | `scene_name`, `town`, `weather`, `time_of_day`, `traffic_density`, `seed`, `scenario_type`, `carla_version`, `generator_commit`, `fixed_delta_seconds`, `two_pass`, `ego` {`actor_id`, `blueprint`, `mount` {x, y, z, pitch, yaw, roll} relative to the ego actor}, `rig` {`name`, `face_size_px`, `faces` {F: {pitch, yaw, roll}, …}}, `crash_frame` |
| `frames.jsonl.gz` | One JSON object per simulator tick: `frame`, `t_s`, `actors` (all actors, ego included, no radius limit), `ego` {`actor_id`, `control` {throttle, steer, brake}, `imu` {acc [3], gyro [3]}} |
| `events.json` | List of {`type`, `frame`, `t_s`, `participants` [actor ids], `source`} |
| `collisions.jsonl` | One object per collision-sensor event: `frame`, `t_s`, `actor_id`, `other_id`, `impulse` [3] |
| `recorder.log` | CARLA recorder log, kept for re-rendering |
| `images/CUBE_{F,R,B,L,U,D}/<frame:06d>.jpg` | RGB per cube face (90° FOV) |
| `inst/CUBE_{F,R,B,L,U,D}/<frame:06d>.png` | Instance segmentation: R = semantic tag, G + 256·B = actor id |

Each actor object has `id`, `type_id` (blueprint id), `role` (`ego`, `scenario`,
`background`, `parked`, `walker`), `loc` [x, y, z], `rot` [pitch, yaw, roll] (degrees),
`vel` [3] (m/s), `acc` [3] (m/s²), `ang_vel` [3] (deg/s), `extent` [3] (half-sizes of the
bounding box, x along the heading) and `bbox_loc` [3] (box-centre offset in the actor frame).
OpenDRIVE maps for the BEV rasters are read from `<raw_root>/maps/<town>.xodr` (or
`<scene>/map.xodr`).

### Exported dataset (`<data_root>/`)

Written by `scripts/export.py`, with labels added by `scripts/derive_labels.py`. Frames are
right-handed (see Conventions). Frame 0 of each scene is dropped. Samples are at 10 Hz; every
5th sample is a keyframe (2 Hz).

```
<data_root>/
├── manifest.json            dataset_version, exported_at, carla_versions, generator_commits,
│                            label_version, scenes {name: {seed, carla_version, generator_commit}}
├── splits.json              {"train": [scene names], "val": [...], "test": [...]}
├── v2.0/<table>.json        nuScenes-style tables (below)
├── ext/<table>/<scene>.parquet       extension tables, one file per scene (below)
├── samples/CUBE_<F>/<scene>__CUBE_<F>__<frame:06d>.jpg   RGB per face
├── samples/INST_<F>/<scene>__INST_<F>__<frame:06d>.png   instance PNG (R = tag, G + 256·B = actor id)
├── samples/EGO_<F>/<scene>__EGO_<F>__<frame:06d>.png     ego mask: 0 none, 1 ego_vehicle, 2 ego_rider
├── maps/bev/<sample_token>.png        BEV class raster, uint8 class index
├── maps/bev_valid/<sample_token>.png  BEV validity, uint8 bit field (bit k = class k has map data)
├── tracks/gt/equirect/<scene>.txt     ground-truth MOT tracks (ego excluded)
└── logs/<scene>.log                   CARLA recorder log
```

`<F>` is a cube face: F (front), L (left), B (back), R (right), U (up), D (down). Channels are
named from the measured face direction.

**Tokens** are deterministic 32-character hex strings (`common/tokens.py`), for example
`sample_token(scene_name, frame)` and `instance_token(scene_name, actor_id)`. Re-exporting a
scene gives the same tokens.

#### nuScenes-style tables (`v2.0/*.json`)

| Table | Fields |
|---|---|
| `log` | token, logfile, vehicle, date_captured, location, town, weather, time_of_day, traffic_density, seed, scenario_type, split |
| `scene` | token, log_token, nbr_samples, first_sample_token, last_sample_token, name, description, town, weather, time_of_day, traffic_density, seed, scenario_type, split |
| `sample` | token, timestamp (µs), scene_token, frame, is_keyframe, prev, next |
| `sample_data` | token, sample_token, ego_pose_token, calibrated_sensor_token, timestamp, fileformat, is_key_frame, width, height, filename, channel, prev, next. One row per RGB and instance channel per sample |
| `sensor` | token, channel (`CUBE_*`, `INST_*`), modality (`camera`) |
| `calibrated_sensor` | token, sensor_token, translation (ego frame, m), rotation (quaternion w, x, y, z of the optical frame), camera_intrinsic (3×3), width, height. One set per scene (the mount varies per scene) |
| `ego_pose` | token, timestamp, translation, rotation. Global pose of the level ego frame |
| `category` | token, name, description, index. The fine classes, plus `ego.motorcycle` and `ego.rider` with index −1 |
| `attribute` | token, name, description |
| `instance` | token, category_token, category_name, nbr_annotations, first_annotation_token, last_annotation_token, actor_id, is_ego |
| `sample_annotation` | token, sample_token, instance_token, attribute_tokens, visibility_token, translation (box centre, global, m), size (w, l, h, m), rotation (quaternion), yaw (rad), velocity [vx, vy] (m/s), acceleration [ax, ay] (m/s²), yaw_rate (rad/s), visible_px, category_name, num_lidar_pts, num_radar_pts. **The ego is excluded**, and only agents within 80 m are annotated |

Fine classes and their order (class indices): `car`, `van`, `truck`, `bus`, `motorcycle`,
`scooter`, `bicycle`, `pedestrian` (`configs/dataset/categories.yaml`). Attributes:
`vehicle.{moving,stopped,parked}`, `cycle.{with_rider,without_rider}`,
`pedestrian.{moving,standing}`.

#### Extension tables (`ext/<table>/<scene>.parquet`)

Column lists are fixed in `src/ptw_risk/common/schemas.py`. Read and write them with
`common/io/ext_store.py` (`read_ext_table(data_root, table, scenes=None)`). Positions and
velocities are in the global frame unless stated otherwise.

| Table | One row per | Columns |
|---|---|---|
| `agent_state` | actor per tick (ego included) | scene_token, sample_token, frame, t_us, instance_token, actor_id, category, is_ego, x_m, y_m, z_m (box centre), yaw_rad, pitch_rad, roll_rad, vx_mps, vy_mps, vz_mps, ax_mps2, ay_mps2, az_mps2, yaw_rate_rps, w_m, l_m, h_m |
| `ego_state` | sample | scene_token, sample_token, t_us, x_m, y_m, z_m, yaw_rad, speed_mps, accel_mps2, yaw_rate_rps, lean_true_rad (kinematic, atan(v·ω/g)), lean_imu_rad, throttle, steer, brake |
| `imu` | IMU tick | scene_token, t_us, acc_{x,y,z}_mps2, gyro_{x,y,z}_rps |
| `visibility` | instance × cube face × sample | sample_token, instance_token, face, visible_px, x1, y1, x2, y2 (tight box, face pixels) |
| `lane` | annotation | sample_token, instance_token, road_id, lane_id, lane_type, is_junction (agents outside every lane: road_id "-1", lane_type "none") |
| `event` | event | scene_token, event_type, t_us, sample_token, participants (`;`-joined instance tokens), source (`script`, `human`) |
| `action` | instance × sample | scene_token, sample_token, instance_token, action, action_id. Written by `derive_labels` |
| `pair_label` | ordered pair within 50 m × sample | scene_token, sample_token, sender_instance, receiver_instance, min_gap_m, t_min_s, dspeed_mps, collision, y_conflict, risk_level, future_complete. Written by `derive_labels` |
| `virtual_sensor` | view of a format (`ext/virtual_sensor/<format>.parquet`) | format, view, camera_model, yaw_rad, pitch_rad, fov_rad, width_px, height_px, view_tag |
| `category_map` | fine class (`ext/category_map/all.parquet`) | fine_class, qwen_class, coco_id |

Pedestrian velocity and acceleration are recomputed from positions by central difference;
CARLA reports zero for AI walkers.

#### Labels (`configs/dataset/labels.yaml`, version 2.0)

- **Pair labels:** for each ordered pair within 50 m at sample t, over [t, t + 5 s]:
  - `min_gap_m`: smallest distance between the two box footprints;
  - `t_min_s`: time of that minimum;
  - `dspeed_mps`: sender speed minus receiver speed at that time.

  `y_conflict` is true when `min_gap_m` < 1.0 m or the pair collides. `risk_level` is 3 for a
  collision or a gap ≤ 0; 2 for a gap ≤ 1.0 m within 3 s; 1 for a gap ≤ 2.5 m within 5 s;
  otherwise 0. Samples with less than 5 s of future are dropped (`future_complete`).
- **Actions:** one per instance per sample, the first rule that fires in the order `parked`,
  `stopped`, `crossing`, `lane_change`, `filtering`, `overtaking`, `turning`, `moving`.
  `action_id` indexes the `actions` list: moving 0, stopped 1, parked 2, turning 3,
  lane_change 4, crossing 5, filtering 6, overtaking 7.

#### Other files

- **BEV rasters** (`maps/bev`): ego-centred, array shape 400 × 200 (rows along x, from
  +30 m at the top to −30 m; columns along y, from +15 m on the left to −15 m), 0.15 m cells.
  Class indices: 0 driveable, 1 road_line, 2 road_edge, 3 crosswalk, 4 walkway,
  5 background. Built from OpenDRIVE; Town01 and Town02 have no crosswalk data, which the
  validity raster records.
- **Ground-truth MOT tracks** (`tracks/gt/equirect`): MOTChallenge text, one line per box:
  `frame, track_id, x, y, w, h, conf, class, vis, unused`. `frame` is the 1-based sample
  index, `track_id` the CARLA actor id, `class` the COCO id. Boxes are on the 2346 × 1173
  equirectangular frame; a box crossing the seam has x + w > W.

## Status and open items

All task folders of the spec are implemented and unit-tested on CPU (`pytest -q`). Nothing
has yet run against real generated data, the Qwen-Drive weights, the 360 tracker environment or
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
