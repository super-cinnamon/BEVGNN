# PTW 360° Risk Pipeline: Implementation Specification

This document specifies the full implementation of the PTW (powered two-wheeler) risk
pipeline: CARLA data generation, dataset export, Qwen-Drive perception, 360° tracking,
graph construction, the GNN risk model, training stages and evaluation.

It is written for the people and agents implementing the repository. Read sections 1–3
before writing any code. Each later section is one task folder of the repository.

---

## Contents

1. Coding standards (mandatory)
2. Repository layout
3. Configuration system
4. Conventions: frames, units, names
5. Task `generation`: CARLA data generation
6. Task `export`: dataset tables and files
7. Task `labels`: derived labels
8. Task `audit`: dataset validation
9. Task `formats`: the format adapter
10. Task `perception`: Qwen-Drive wrapper and Stage 1
11. Task `tracking`: 360° tracker and YOLO fine-tuning
12. Task `matching`: 3D boxes ↔ tracks ↔ ground truth
13. Task `graphs`: node features and graph builder
14. Task `caching`: Stage 2
15. Task `model`: GNN and heads
16. Task `training`: Stages 3 and 4
17. Task `evaluation`: metrics and benchmark
18. Task `real_data`: 2RLS GoPro ingestion
19. Ego handling (cross-cutting)
20. Data volume and storage plan
21. Milestones and acceptance criteria
22. Things to verify before relying on them

---

## 1. Coding standards (mandatory)

These rules apply to every file. Review every pull request against them.

### 1.1 Separation

- **One task = one folder** under `src/ptw_risk/` (for example `graphs/`).
- **One subtask = one file, or a small group of files** inside that folder (for example
  `graphs/edge_rules.py`, `graphs/edge_features.py`).
- A file does one thing. If its name needs "and", split it.
- Command-line entry points live in `scripts/`, one per task. They only parse arguments,
  load config and call library functions. No logic in scripts.
- Helpers used by more than one task live in `src/ptw_risk/common/`.

### 1.2 Small functions

- A function does **one small, specific job**. Guideline: under ~30 lines, one level of
  abstraction, at most ~4 arguments (group related arguments in a dataclass).
- Split every block into named sub-functions. A reader should understand a top-level
  function by reading only the names of the functions it calls.
- Prefer **pure functions** (inputs → outputs, no hidden state). Side effects (file
  writing, CARLA calls) are isolated in clearly named functions (`write_*`, `spawn_*`).
- Make functions reusable: no task-specific assumptions inside generic helpers
  (for example `project_points_pinhole` must not know about scenes).

### 1.3 Comments and documentation (imperative)

Every module starts with a docstring stating:

```python
"""
edge_features.py

Computes the numeric features attached to each directed edge (sender -> receiver)
of a scene graph: distance, closing speed, closest-approach time and distance,
relative position and velocity seen from the receiver, confidence, lane relation.

Inputs : agent positions, velocities, headings (ego frame, metres, m/s, radians)
Outputs: edge feature matrix [E, 13], normalised as configured in graph/features.yaml
Used by: graphs/build_graph.py
"""
```

Every function has a docstring with purpose, arguments (with **shape, unit and frame**),
return values and an example where useful:

```python
def closest_approach(rel_pos_m: Tensor, rel_vel_mps: Tensor, horizon_s: float) -> tuple[Tensor, Tensor]:
    """
    Time and distance of closest approach for pairs moving at constant velocity.

    The distance |p + v t| is smallest at t* = -(p . v) / |v|^2. We clip t* to
    [0, horizon] so that pairs that are separating get t* = 0 (they are closest now).

    Args:
        rel_pos_m:   [E, 2] sender position minus receiver position, metres, ego frame.
        rel_vel_mps: [E, 2] sender velocity minus receiver velocity, m/s, ego frame.
        horizon_s:   look-ahead horizon, seconds (config: graph.features.horizon_s).

    Returns:
        t_star_s: [E] time to closest approach, seconds, in [0, horizon_s].
        d_star_m: [E] distance at closest approach, metres.
    """
    # Dot products needed by the closed-form solution.
    p_dot_v = (rel_pos_m * rel_vel_mps).sum(dim=-1)
    v_dot_v = (rel_vel_mps * rel_vel_mps).sum(dim=-1)

    # Small epsilon avoids division by zero when both agents move identically.
    t_star_s = (-p_dot_v / (v_dot_v + EPS)).clamp(0.0, horizon_s)

    # Position of the sender relative to the receiver at t*.
    d_star_m = (rel_pos_m + rel_vel_mps * t_star_s[:, None]).norm(dim=-1)
    return t_star_s, d_star_m
```

- Inline comments explain **why**, not what the syntax does.
- Every tensor has its shape in a comment or docstring (`# [N, T, F]`).
- Every non-obvious formula cites its source (paper, section, equation) or this spec
  (for example `# spec §13.3`).

### 1.4 Simplicity

- The simplest correct code wins. No clever one-liners, no metaprogramming, no deep
  class hierarchies. Prefer functions and dataclasses over classes with many methods.
- No premature optimisation. Optimise only after profiling shows a bottleneck, and
  leave the simple version as a comment or test reference.
- Use standard tools: NumPy, PyTorch, PyTorch Geometric, pandas/pyarrow, SciPy,
  OpenCV, Shapely, py-motmetrics. Add a dependency only when it removes real code.

### 1.5 Configuration

- **No magic numbers in code.** Every tunable value (thresholds, sizes, paths, learning
  rates, class lists, seeds) lives in a YAML file under `configs/` (see section 3).
- Code receives typed config objects, never reads YAML directly except through
  `common/config.py`.

### 1.6 Names, types, logging

- Type hints on every function signature.
- Unit and frame suffixes in names: `dist_m`, `speed_mps`, `yaw_rad`, `pos_ego`,
  `pos_global`, `t_us` (microseconds).
- `logging` only, never `print`. One logger per module: `log = get_logger(__name__)`.

### 1.7 Tests

- `tests/` mirrors `src/ptw_risk/`. Every geometry, label and metric function has unit
  tests with hand-computed values (section 21 lists required ones).
- Tests run on CPU in under a few minutes (`pytest -q`).

### 1.8 Existing code

The generator already exists (`configs/rigs.yaml`, `tools/export_360.py`, the audit
script). Move it into this layout incrementally. Do not rewrite working code only for
style; refactor a file to these standards when you next change it.

---

## 2. Repository layout

```
ptw_risk/
├── README.md                      quick start, links to this spec
├── IMPLEMENTATION_SPEC.md         this file
├── configs/                       all editable parameters (section 3)
├── envs/
│   ├── main.yml                   main environment (PyTorch, PyG, CARLA client)
│   └── tracker.yml                isolated env for 360_object_tracking (Python 3.8)
├── external/                      third-party code as git submodules, unmodified
│   ├── Qwen-Drive-1.0/            official code (github.com/QwenLM/Qwen-Drive-1.0)
│   └── 360_object_tracking/       github.com/SpaceTimeLab/360_object_tracking
├── patches/                       minimal patches to external code, one file per change,
│                                  each with a header explaining why
├── scripts/                       thin CLI entry points, one per task
│   ├── generate.py  export.py  derive_labels.py  audit.py
│   ├── make_formats.py  train_perception.py  run_tracker.py
│   ├── finetune_yolo.py  build_cache.py  train_risk.py  evaluate.py
│   └── ingest_real.py
├── src/ptw_risk/
│   ├── common/                    reusable helpers (no task logic)
│   │   ├── config.py              load + validate YAML into dataclasses
│   │   ├── logging_utils.py
│   │   ├── seeding.py
│   │   ├── geometry/
│   │   │   ├── rotations.py       quaternions, yaw/pitch/roll, rotation matrices
│   │   │   ├── carla_frames.py    CARLA (left-handed) -> right-handed conversion
│   │   │   ├── frames.py          global <-> ego <-> sensor transforms
│   │   │   ├── pinhole.py         K matrix, project / unproject, rays
│   │   │   ├── equirect.py        lon/lat <-> pixel, rays, seam wrapping
│   │   │   ├── boxes3d.py         corners, footprint polygons, box gap
│   │   │   └── boxes2d.py         IoU, 360-aware IoU, box from mask
│   │   └── io/
│   │       ├── json_io.py  parquet_io.py  image_io.py  mask_io.py  mot_io.py
│   ├── generation/                section 5
│   ├── export/                    section 6
│   ├── labels/                    section 7
│   ├── audit/                     section 8
│   ├── formats/                   section 9
│   ├── perception/                section 10
│   ├── tracking/                  section 11
│   ├── matching/                  section 12
│   ├── graphs/                    section 13
│   ├── caching/                   section 14
│   ├── model/                     section 15
│   ├── training/                  section 16
│   ├── evaluation/                section 17
│   └── real_data/                 section 18
└── tests/                         mirrors src/ptw_risk/
```

---

## 3. Configuration system

### 3.1 Rules

- YAML files, grouped by task. One file per subject. Defaults live in the YAML, never
  in code.
- `common/config.py` loads a YAML file into a frozen `@dataclass`, checks required keys
  and types, and fails with a clear message. Keep it simple: plain YAML +
  dataclasses (no Hydra).
- Every run writes the fully resolved config next to its outputs (`run_config.yaml`)
  so results are reproducible.
- `configs/paths.yaml` holds every filesystem path. No paths anywhere else.

### 3.2 Files

```
configs/
├── paths.yaml                      data root, cache root, weights, external repos
├── carla/
│   ├── world.yaml                  CARLA version, sync mode, fixed_delta_seconds, towns
│   ├── rigs.yaml                   dash360 cube + bike_dash cameras, exposure, effects
│   ├── ego.yaml                    ego blueprints, per-model mounts, mount jitter
│   ├── traffic.yaml                densities, walker counts, seeds
│   ├── weather.yaml                weather presets per split
│   └── scenarios/<type>.yaml       one file per scenario type, parameter ranges
├── dataset/
│   ├── export.yaml                 sample rates, image formats, which rigs to export
│   ├── categories.yaml             fine classes -> Qwen-Drive class -> COCO id
│   ├── labels.yaml                 horizons, thresholds, risk levels, action rules
│   ├── bev_map.yaml                grid ranges, resolution, map classes
│   └── splits.yaml                 held-out towns and weathers
├── formats/
│   ├── budget.yaml                 matched pixel budget
│   ├── equirect.yaml  nuscenes6.yaml  cube4.yaml  wide4.yaml
├── perception/
│   ├── qwen_drive.yaml             checkpoint, input size, view tags, classes
│   ├── stage1.yaml  stage1b.yaml   trainable modules, LRs, epochs, data mix
├── tracking/
│   ├── tracker.yaml                env name, detector weights, thresholds
│   └── yolo_finetune.yaml
├── matching.yaml                   IoU threshold, GT matching distance
├── graph/
│   ├── builder.yaml                edge rule, radii, confidence floor
│   └── features.yaml               horizon, normalisation constants, history length
├── model/
│   ├── gnn.yaml  heads.yaml
├── training/
│   ├── stage3.yaml  stage4.yaml
└── eval/
    ├── metrics.yaml  benchmark.yaml
```

### 3.3 Example: `configs/graph/builder.yaml`

```yaml
# Which pairs of agents get an edge. See spec §13.3.
edge_rule: future_closeness     # one of: radius | knn | future_closeness | all
radius_m: 20.0                  # used by: radius
knn_k: 2                        # used by: knn
close_now_m: 8.0                # future_closeness: always connect if closer than this
close_future_m: 4.0             # future_closeness: connect if closest approach below this
all_pairs_max_m: 50.0           # used by: all
confidence_floor: 0.2           # drop detections below this before building the graph
directed: true                  # store every pair in both directions
```

### 3.4 Example: `configs/formats/budget.yaml`

```yaml
# Matched pixel budget: every format gets the same total pixel count, anchored on
# Qwen-Drive's native input (6 views x 896 x 512 = 2,752,512 px). See spec §9.3.
total_pixels: 2752512
derived_sizes:
  nuscenes6: {views: 6, width: 896,  height: 512}
  equirect:  {views: 1, width: 2346, height: 1173}
  cube4:     {views: 4, width: 830,  height: 830}
  wide4:     {views: 4, width: 1106, height: 622}
also_run_native: true           # second condition: each format at its native size
```

---

## 4. Conventions: frames, units, names

| Item | Convention |
|---|---|
| Handedness | Right-handed everywhere outside `generation/`. CARLA is left-handed: convert in `common/geometry/carla_frames.py` only: y → −y, pitch → −pitch, yaw → −yaw, roll unchanged (verify, §22). |
| Ego frame | Origin on the ground below the 360 camera rig; x forward, y left, z up; **level** (no roll). |
| Global frame | Right-handed version of the CARLA world frame. |
| Sensor frame | x right, y down, z forward (OpenCV convention) for pinhole views. |
| Units | metres, seconds, radians, m/s. Timestamps in microseconds (int64). |
| Boxes | centre (x, y, z), size (w, l, h), yaw and quaternion. Length along the heading. |
| Angles in images | Equirect longitude λ: 0 = forward, positive = left. Latitude φ positive up. |
| Sample rates | 10 Hz samples everywhere; 2 Hz keyframes (every 5th sample) for Stage 1. |
| Real footage | Horizon-levelled by the GoPro: world level, ego body tilts in the image. |

---

## 5. Task `generation`: CARLA data generation

Folder `src/ptw_risk/generation/`.

### 5.1 Two-pass design

Generation is split into two passes so that labels can be computed for every scene while
images are rendered only when needed (storage plan in §20).

| Pass | File | Does | Stores |
|---|---|---|---|
| 1 | `pass1_simulate.py` | Runs the scenario with physics, no cameras | CARLA recorder log, `frames.jsonl` (all actors, every tick), `events.json`, collision sensor data |
| 2 | `pass2_render.py` | Replays the recorder log, poses the ego, renders all cameras | Images, instance masks |

`replay_check.py` compares pass-1 and pass-2 actor positions and crash timing and fails
if the maximum deviation exceeds `world.yaml: replay_max_dev_m`. If replay proves
unreliable, fall back to single-pass generation (config flag `two_pass: false`).

### 5.2 Subtasks (one file each)

| File | Responsibility |
|---|---|
| `world_setup.py` | Connect, load town, synchronous mode, `fixed_delta_seconds = 0.1`, disable map-placed parked vehicles (environment objects), set weather |
| `rig_builder.py` | Build camera blueprints from `rigs.yaml`: dash360 cube (6 × 90°, RGB + instance segmentation), optional bike_dash rig. Manual exposure; bloom, depth of field, motion blur off. No LiDAR. |
| `ego_spawner.py` | Pick the ego blueprint (motorcycles and scooters only), apply the per-model mount from `ego.yaml`, apply per-scene mount jitter (dash360 only) and record the actual mount |
| `traffic_spawner.py` | Background vehicles, walkers, parked actors (spawned ourselves so they have actor IDs) |
| `scenarios/<type>.py` | One file per scenario type (cut-in, door opening, pedestrian step-out, right hook, red-light runner, blocked merge, filtering conflict, near-miss variants, and hard negatives with agents 1–3 m from the ego) |
| `scenario_runner.py` | Run one scenario from its YAML parameters; write scripted actor states and triggers |
| `recorder.py` | Log every actor at every tick (no radius limit), ego IMU, controls |
| `lean_pose.py` | Kinematic lean: θ = atan(v · yaw_rate / g). Option B (default): stored as metadata only. Option A′ (test): ego posed with lean, cameras kept level at the leaned mount position (lateral shift = mount height · sin θ) |
| `stop_conditions.py` | Scene length; keep recording `post_crash_s` (≥ 5 s) after a collision; drop frame 0 |

### 5.3 Rules

- Every scene has a seed; record seeds, CARLA version and generator commit in the
  manifest (§6.4).
- The ego is never hidden or cropped from images (§19).

---

## 6. Task `export`: dataset tables and files

Folder `src/ptw_risk/export/`. Reads the raw per-scene output (`frames.jsonl`,
`graph.jsonl.gz`, `events.json`, image folders) and writes the dataset below.

### 6.1 Folder layout of the dataset

```
<DATA_ROOT>/
├── manifest.json            versions: dataset, CARLA, generator commit, label scripts
├── v2.0/                    nuScenes-style JSON tables (devkit-compatible)
├── ext/                     extension tables (Parquet)
├── samples/CUBE_{F,R,B,L,U,D}/      RGB (JPEG)
├── samples/INST_{F,R,B,L,U,D}/      instance segmentation (lossless PNG; R = semantic tag)
├── samples/EGO_{F,R,B,L,U,D}/       ego masks: 0 none, 1 ego_vehicle, 2 ego_rider
├── maps/bev/<sample>.png            400 × 200 map class raster
├── maps/bev_valid/<sample>.png      per-class validity (e.g. no crosswalk data)
├── tracks/gt/equirect/<scene>.txt   ground-truth MOT tracks (ego excluded)
├── logs/<scene>.log                 CARLA recorder logs (kept for re-rendering)
└── splits.json
```

### 6.2 Core tables (nuScenes-compatible)

One writer file per table in `export/nuscenes_tables/`:

| Table | Key fields |
|---|---|
| `log`, `scene` | town, weather, time of day, traffic density, seed, scenario type, split |
| `sample` | 10 Hz; `is_keyframe` flag every 5th sample |
| `sample_data` | one row per sensor per sample |
| `sensor`, `calibrated_sensor` | cube faces (RGB, instance), actual mount per scene |
| `ego_pose` | global pose per sample |
| `category`, `attribute` | fine classes; motion, rider, door, pedestrian state |
| `instance` | one per actor; CARLA actor ID; `is_ego` flag; ego categories `ego.motorcycle`, `ego.rider` |
| `sample_annotation` | 3D box, velocity, acceleration, yaw rate, attributes, visible pixels. **Ego excluded.** |

Fixes from the audit, applied here:

- Channel names: `CAM_BACK_LEFT` points left, `CAM_BACK_RIGHT` points right.
- Pedestrian velocity and acceleration from positions (central difference), never from
  CARLA's walker velocity (which is zero for AI walkers).
- Frame 0 of each scene dropped.

### 6.3 Extension tables (Parquet), one writer file each in `export/ext_tables/`

| Table | Fields |
|---|---|
| `ego_state` | speed, acceleration, yaw rate, true (kinematic) lean, noisy IMU lean, controls |
| `imu` | accelerometer, gyro (per tick) |
| `agent_state` | every actor, every tick: pose, velocity, acceleration, box, is_ego |
| `visibility` | instance × face: visible pixels, tight 2D box |
| `lane` | per annotation: road ID, lane ID, lane type, junction flag |
| `action` | per instance per sample (from `labels/`) |
| `pair_label` | per sample, ordered pairs within 50 m (from `labels/`) |
| `event` | collisions, scenario triggers, participants, source (script / human) |
| `virtual_sensor` | per format and view: camera model, yaw, pitch, FOV, width, height, view tag |
| `category_map` | fine class → Qwen-Drive class → COCO id (from `categories.yaml`) |

### 6.4 Other files

| File | Responsibility |
|---|---|
| `ego_masks.py` | Ego masks from instance ID == ego actor ID, split by semantic tag (rider vs motorcycle) |
| `visibility.py` | Visible pixels and tight 2D boxes per instance per face |
| `bev_maps/rasterize_xodr.py` | Per-sample ego-centred map rasters from OpenDRIVE: x ∈ [−30, 30] m, y ∈ [−15, 15] m, 0.15 m, 6 classes (driveable, road line, road edge, crosswalk, walkway, background) |
| `bev_maps/validity.py` | Mask classes with no source data (Town01/Town02 have no crosswalk polygons) |
| `mot_tracks.py` | Ground-truth MOT tracks on the equirectangular frame (ego excluded); boxes crossing the seam use the unwrapped convention (u₂ may exceed W) |
| `manifest.py`, `splits.py` | Versions and seeds; splits by held-out town and weather |

---

## 7. Task `labels`: derived labels

Folder `src/ptw_risk/labels/`. Pure functions computing labels from `agent_state`.
Thresholds in `configs/dataset/labels.yaml`. Labels are recomputed by versioned scripts,
never stored as fixed truth.

| File | Responsibility |
|---|---|
| `kinematics.py` | Central-difference velocity and acceleration from positions |
| `box_gap.py` | Distance between oriented box footprints (Shapely) |
| `pair_future.py` | For each ordered pair within 50 m at sample t, over [t, t + 5 s]: minimum box gap, time of minimum, speed difference at that time |
| `collisions.py` | Ego collisions from the collision sensor; agent–agent collisions from box overlap (gap ≤ 0) |
| `risk_levels.py` | `y_conflict` = minimum gap < δ (default 1.0 m) within the horizon, or a collision; `risk_level` 0–3 from gap and time thresholds |
| `actions.py` | TITAN-style labels from trajectories, lanes and driver logs: moving, stopped, parked, turning, lane change, crossing, filtering, overtaking |
| `future_mask.py` | Flag samples whose future is shorter than the horizon (excluded from pair labels) |

---

## 8. Task `audit`: dataset validation

Folder `src/ptw_risk/audit/`. One file per check group (inventory, integrity,
coordinates, cube, identity, classes, motion, map, labels, lean, formats, splits, ego).
Integrate the existing audit script into this structure. Output: `table.md`,
`results.json`, evidence images. Add the ego checks from §19.4.

---

## 9. Task `formats`: the format adapter

Folder `src/ptw_risk/formats/`. Pure geometry, no weights.

### 9.1 Formats

| Format | Views | Layout | Size (matched budget) | View tags |
|---|---|---|---|---|
| `nuscenes6` | 6 | yaw 0°, ±55°, ±110°, 180°; 70° FOV, rear 110° | 896 × 512 | front, front-left, front-right, back-left, back-right, back |
| `cube4` | 4 | yaw 0°, 90°, 180°, 270°; 90° FOV | 830 × 830 | front, left, back, right |
| `wide4` | 4 | as in 360_object_tracking (read its code; else 0°, 90°, 180°, 270°), 120° FOV | 1106 × 622 | front, left, back, right |
| `equirect` | 1 | full sphere | 2346 × 1173 | new text tag `<PANORAMA VIEW>` (ordinary tokens) |

### 9.2 Files

| File | Responsibility |
|---|---|
| `virtual_sensors.py` | Build view definitions from `configs/formats/*.yaml`; write `virtual_sensor` rows |
| `rays.py` | Unit ray per output pixel for pinhole and equirect views (uses `common/geometry`) |
| `resample.py` | Sample the cube (or a real panorama) along rays: bilinear for images, nearest for masks |
| `pixel_density.py` | Pixels per radian needed per view vs available (cube face width / 2); log a warning when upsampling |
| `lean.py` | Lean handling. Real footage is already horizon-levelled → identity. Synthetic option A′ needs no correction either. Kept as a module so the behaviour is explicit and testable |
| `build_format.py` | Top-level: frame → views + calibrations + tags for one format |

### 9.3 Rules

- Every format is derived from the same source frame.
- Two conditions: matched pixel budget (default) and native size (`also_run_native`).
- With 1024 px cube faces (512 px/rad), the 70° nuScenes-like views need about
  640 px/rad (~1.25× upsampling): log it, don't hide it.

---

## 10. Task `perception`: Qwen-Drive wrapper and Stage 1

Folder `src/ptw_risk/perception/`. **Wrap the official Qwen-Drive code; do not
reimplement it.** Read `external/Qwen-Drive-1.0` first and keep our changes in thin
wrapper modules. Any unavoidable change to the official code goes in `patches/` with a
header explaining why.

### 10.1 What the official model does (from the technical report)

- Input: Nᵥ views with calibrations (6 or 8 in their experiments), 896 × 512 each,
  with view tags (8 canonical directions, ordinary vocabulary tokens).
- Two feature streams per view: vision-encoder features Fᵛ and VLM output features Fᵐ.
- Depth-based view transform (lift-splat / voxel style): a depth network predicts a
  categorical depth distribution per pixel (no depth supervision); each voxel centre is
  projected into each view with the calibration and gathers
  V(p) = Σᵢ Dᵢ(u, v, d) · Fᵛᵢ(u, v). The volume keeps its height.
- A simple feature pyramid on Fᵐ; a query-based BEV transformer whose queries are
  initialised from the height-collapsed V and that alternates BEV self-attention with
  deformable cross-attention to the pyramid.
- Heads: DETR-style 3D detection decoder with deformable attention; occupancy (3D UNet);
  BEV map (UNet).
- Losses: L_det = Σ over decoder layers (2 · focal + 0.75 · L1), Hungarian matching;
  L_map = 100 · focal + Lovász; occupancy loss (disabled here).
- Their recipe: head-only training, then joint training with the head at a learning
  rate 20× that of the VLM.

### 10.2 Files

| File | Responsibility |
|---|---|
| `load_model.py` | Load the released Qwen-Drive-1.0 checkpoint (perception path only; planning expert not loaded) |
| `camera_models.py` | One projection interface used by both the depth lift and the BEV cross-attention: `project(points_3d, camera) -> (u, v, depth_value, valid)`. Pinhole: depth = forward z. Spherical (equirect): depth = straight-line range. Locate every projection call in the official code and route it through this module |
| `depth_bins.py` | Depth-bin definition per camera model (forward depth vs range) |
| `class_head.py` | Replace the 7-class detection layer with our fine classes and attributes; keep box regression weights |
| `heads_config.py` | Disable the occupancy branch (no labels); keep detection and map |
| `dataset.py` | Dataset reading 2 Hz keyframes in any format + nuScenes (original motorcycle and bicycle classes) with the configured mixing ratio |
| `losses.py` | Call the official losses; ego is never a target (§19) |
| `train_stage1.py` | Stage 1 (§16.1) |
| `extract_queries.py` | Forward hook returning, per frame: query vectors [Q, d], boxes [Q, 10], class logits, confidence, map probabilities |

---

## 11. Task `tracking`: 360° tracker and YOLO fine-tuning

Folder `src/ptw_risk/tracking/`.

| File | Responsibility |
|---|---|
| `run_tracker.py` | Call `external/360_object_tracking` in its isolated environment (`envs/tracker.yml`) through a subprocess; input: equirect frames; output: MOT text files |
| `mot_io.py` | Read and write MOT files (shared with `export/`) |
| `ego_filter.py` | Fallback safety filter: drop detections overlapping the ego mask by > 50%; log every firing |
| `yolo_finetune/build_dataset.py` | YOLO labels on all formats: COCO classes + `ego_rider` + `ego_vehicle` |
| `yolo_finetune/train.py` | Fine-tune YOLOv12 (same version and size as the tracker), Ultralytics, pinned version |
| `swap_detector.py` | Point the tracker at the fine-tuned weights; ego-class detections are dropped before tracking |

The tracker always receives the equirectangular frame, whatever format Qwen-Drive gets.

---

## 12. Task `matching`: 3D boxes ↔ tracks ↔ ground truth

Folder `src/ptw_risk/matching/`. No weights. Thresholds in `configs/matching.yaml`.

| File | Responsibility |
|---|---|
| `project_boxes.py` | Qwen-Drive 3D box → 8 corners → equirect pixels → 2D box (unwrap across the seam) |
| `iou360.py` | IoU allowing the seam: best of shifts −W, 0, +W |
| `hungarian.py` | Thin wrapper on `scipy.optimize.linear_sum_assignment` + rejection threshold |
| `query_track_match.py` | Queries ↔ tracks, cost 1 − IoU360, reject IoU < 0.3; output track ID and COCO class per query |
| `query_gt_match.py` | Queries ↔ ground-truth instances, cost = BEV centre distance, reject > 2 m. Used for label transfer and evaluation only |

---

## 13. Task `graphs`: node features and graph builder

Folder `src/ptw_risk/graphs/`. Parameters in `configs/graph/`.

### 13.1 Nodes

| File | Responsibility |
|---|---|
| `node_state.py` | Normalised state: (x/50, y/50, vx/30, vy/30, cos ψ, sin ψ, w/5, l/10); constants from config |
| `track_velocity.py` | Velocity from track history (metric-space Kalman filter); `has_history` flag |
| `map_under_agent.py` | Map-class probabilities in the BEV cell under each agent |
| `node_input.py` | Card: [query vector; state; class probs; confidence; map probs; has_history; is_ego] |
| `ego_node.py` | Ego node from `ego_state`/IMU (query vector = zeros, is_ego = 1). Never from detections |
| `history.py` | Stack the last T = 5 frames per track: [N, T, F] |

### 13.2 Edges

| File | Responsibility |
|---|---|
| `edge_rules.py` | `radius`, `knn`, `future_closeness`, `all` (one small function each) |
| `edge_features.py` | 13 features: distance, closing speed, t*, d*, receiver-frame relative position (2) and velocity (2), confidence product, lane relation one-hot (same / adjacent / other / unknown) |
| `lane_relation.py` | Lane relation from lane IDs (map head or ground-truth lane table) |
| `build_graph.py` | Assemble a PyG `Data` object |
| `label_transfer.py` | Through `query_gt_match`: matched nodes inherit action labels; edges inherit pair labels of the matched ground-truth pair; false positives get "no object" and risk 0; uncovered risky ground-truth pairs are recorded as misses |

### 13.3 Formulas (spec reference)

- p = pⱼ − pᵢ, v = vⱼ − vᵢ (sender j, receiver i)
- t* = clip(−p·v / ‖v‖², 0, T_h), d* = ‖p + v t*‖, closing = −p·v / ‖p‖
- p′ = R(−ψᵢ) p, v′ = R(−ψᵢ) v
- Future closeness rule: ‖p‖ < r_close or (0 < t* ≤ T_h and d* ≤ δ)

### 13.4 PyG `Data` fields per sample

`x_hist [N, T, F]`, `pos [N, 2]`, `vel [N, 2]`, `heading [N]`, `conf [N]`,
`ego_idx`, `edge_index [2, E]`, `edge_attr [E, 13]`, `y_action [N]`, `y_pair [E]`,
`y_scene`, `gt_instance [N]` (−1 for false positives), `scene_token`, `sample_token`.

---

## 14. Task `caching`: Stage 2

Folder `src/ptw_risk/caching/`. Nothing learns.

| File | Responsibility |
|---|---|
| `run_perception_cache.py` | Frozen Qwen-Drive over every 10 Hz sample, per format → `cache/<format>/<model_ver>/<scene>.pt` |
| `run_tracking_cache.py` | Tracker over each scene's equirect frames |
| `run_matching_cache.py` | Query ↔ track and query ↔ ground truth |
| `run_graph_cache.py` | Graphs per edge rule → `graphs/<format>/<model_ver>/<rule>/<scene>.pt` |
| `cleanup.py` | Optional: delete rendered images of scenes outside the kept set once cached (§20) |

Checkpoint after Stage 2: tracking quality and graph recall of risky pairs (§17).

---

## 15. Task `model`: GNN and heads

Folder `src/ptw_risk/model/`. Sizes in `configs/model/`.

| File | Responsibility |
|---|---|
| `history_encoder.py` | MLP + GRU over [N, T, F] → [N, d] |
| `gnn_layer.py` | GATv2-style attention with edge features (PyG `GATv2Conv(edge_dim=…)`), plus a log-confidence bias on sender logits, residual + LayerNorm + feed-forward |
| `gnn.py` | Stack of K layers (default 2) |
| `heads.py` | Node head (action logits), edge head (MLP on [hᵢ; hⱼ; eⱼᵢ] → pair risk), scene risk = max over edges into the ego, with the culprit index |
| `losses.py` | Cross-entropy (actions), focal or weighted BCE (pairs; ~0.6–0.9% positives), BCE (scene); learned uncertainty weighting Σ exp(−s_k) L_k + s_k |
| `risk_model.py` | Composes the above; `forward(data) -> dict` |
| `baselines.py` | No-edge baseline (empty edge index), and a categorical-edge baseline in the style of roadscene2vec |

---

## 16. Task `training`: training stages

Folder `src/ptw_risk/training/`. Shared helpers: `freeze.py` (freeze/unfreeze by module
name list from config), `optim.py` (parameter groups with LR ratios), `loop.py`
(generic epoch loop, early stopping, checkpointing), `checkpoints.py`.

| Stage | File | Trains | Frozen | Data | Done when |
|---|---|---|---|---|---|
| 0 | (generation + export) | – | – | CARLA | audit passes |
| 1 | `perception/train_stage1.py` | depth lift, BEV transformer, detection decoder (new class layer), map head | vision encoder, VLM | 2 Hz keyframes, CARLA + nuScenes mix; **once per format**, same budget | validation mAP plateaus (check motorcycle AP alone) |
| 1b (opt.) | `perception/train_stage1b.py` | + LoRA on VLM, encoder at 1/20 of the head LR | – | + real / general images to avoid forgetting | only if Stage 1 is clearly insufficient |
| 2 | `caching/` | nothing | everything | all 10 Hz samples | graph recall ≈ 100% |
| 3 | `training/stage3_train.py` | history encoder, GNN, heads, loss weights | perception (not run) | cached graphs | validation PR-AUC plateaus |
| 4 (opt.) | `training/stage4_joint.py` | detection decoder (+ BEV transformer), GNN, heads | encoder, VLM | live perception; risk loss + detection loss, small LRs | ablation only |
| 5 | `evaluation/` | nothing | everything | held-out town + weather, real 2RLS | – |

Stage 3 runs all ablations: edge rules, no-edge baseline, with/without query vectors,
the four formats, learning curves (25 / 50 / 100% of data).

---

## 17. Task `evaluation`: metrics and benchmark

Folder `src/ptw_risk/evaluation/`. One metric per file.

| File | Metric |
|---|---|
| `detection.py` | nuScenes-style centre-distance mAP per class (motorcycle separately) |
| `detection_by_direction.py` | Detection recall vs angle around the ego (seam and corner effects) |
| `tracking.py` | IDF1, ID switches (py-motmetrics) against ground-truth MOT |
| `graph_recall.py` | Fraction of ground-truth risky pairs that received an edge |
| `risk.py` | PR-AUC and recall at fixed precision for pairs and scenes; per scenario type |
| `ego_metrics.py` | Ego false-positive rate (2D and 3D) and near-ego recall (agents within 3 m) |
| `compute_cost.py` | Visual tokens and inference time per format |
| `learning_curve.py` | Metric vs training-set fraction |
| `benchmark_report.py` | One table and figures per format × condition |

---

## 18. Task `real_data`: 2RLS GoPro ingestion

Folder `src/ptw_risk/real_data/`. Real data uses the same schema without ground-truth
tables.

| File | Responsibility |
|---|---|
| `export_equirect.py` | GoPro 360 → horizon-levelled equirectangular frames at 10 Hz |
| `telemetry.py` | Extract GPS and IMU from the GPMF stream |
| `ego_pose.py` | Ego pose and velocity from GPS + IMU |
| `write_tables.py` | `scene`, `sample`, `sensor` (`CAM_360`, spherical), `ego_pose`, `imu` |
| `hand_labels.py` | Import hand labels: risky moments into `event` (source = human), ego masks on a frame subset |

---

## 19. Ego handling (cross-cutting)

Goal: the models learn that the ego motorcycle and ego rider are "self", and still detect
real agents very close to the ego.

1. **Visible, never hidden.** Ego pixels stay in every image. No cropping, blanking or
   ignore masks in the input.
2. **Labelled.** Ego masks per face (ego_vehicle / ego_rider), resampled into every
   format; ego rows in `instance` with `is_ego`.
3. **Not a target.** The ego is excluded from 3D detection targets, ground-truth tracks
   and pair labels. A query predicting an object at the ego is unmatched and trained
   towards "no object".
4. **Checks** (in `audit/ego.py` and `evaluation/ego_metrics.py`): mask coverage per face,
   mask purity, ego false-positive rate, near-ego recall, confusion of ego_rider vs
   pedestrian vs other riders.
5. **Diversity.** Ego sampled from all motorcycle and scooter blueprints, per-model
   mount, mount jitter on dash360; hard-negative scenarios with agents 1–3 m away.
6. **Fallback.** Rule-based filter (2D overlap > 50% with the ego mask, 3D within 1.5 m
   of the ego origin), logged so failures of the learned models are measurable.
7. **Real data.** Hand-labelled ego masks on a few hundred GoPro frames across lighting
   conditions, to test transfer of "self" recognition.

---

## 20. Data volume and storage plan

| Tier | Scenes | Simulated time | Purpose |
|---|---|---|---|
| Pilot | ~40 | ~15 min | End-to-end pipeline check |
| Perception set (images kept) | ~300 | ~2 h | Stage 1 (~13K keyframes) |
| Full risk set | ~1,000 | ~6 h | Stages 2–3; 75–100 risky scenes per scenario type; mix ≈ 40% normal, 35% near-miss, 25% crash |

- Measured raw size of the v1.0 pilot: ~0.85 GB per scene.
- Keep pass-1 logs for all scenes. Keep images only for the perception set and the
  test split. For other scenes: render → cache → delete (`caching/cleanup.py`).
  Re-render from logs if needed.
- Decide on more data from learning curves, adding scenario types with the weakest recall.
- Real test set: ~200–300 hand-labelled risky moments + a similar number of normal ones.

---

## 21. Milestones and acceptance criteria

| # | Milestone | Acceptance |
|---|---|---|
| M0 | Skeleton, configs, `common/` geometry | Unit tests pass (list below) |
| M1 | Two-pass generation on 3 scenes | Replay deviation below threshold; collision timing matches; render time and size per scene reported |
| M2 | Export + labels + audit v2 on the 40-scene pilot | All audit blockers from v1.0 resolved |
| M3 | Formats | Round-trip tests; all 4 formats visually checked; pixel-density warnings logged |
| M4 | Qwen-Drive wrapper | Released weights reproduce sensible boxes on a nuScenes sample; zero-shot runs on nuscenes6 and cube4; spherical projection unit-tested |
| M5 | Stage 1 per format | Validation mAP reported per class and per direction |
| M6 | Tracking + YOLO fine-tune | IDF1 and ID switches on ground truth; ego false-positive rate before vs after fine-tuning |
| M7 | Matching, caching, graphs | Graph recall of risky pairs ≈ 100% on validation |
| M8 | GNN, Stage 3 | Beats the no-edge baseline on validation PR-AUC |
| M9 | Benchmark | Report across formats, conditions, scenario types, learning curves |
| M10 | Optional Stages 1b / 4 | Ablation results |
| M11 | Real data | Tracking and ego metrics on hand-labelled 2RLS frames |

**Required unit tests (hand-computed values):**

- CARLA → right-handed conversion with a known actor to the left (y > 0).
- Pinhole pixel → ray → pixel round trip; equirect round trip; seam wrapping.
- Equirect positions: forward at u = W/2, left at W/4, right at 3W/4.
- Box corners and footprint gap for two known boxes.
- IoU360 on a box crossing the seam.
- Closest approach on the reference scene: Car A (t* = 3.00 s, d* = 0.00 m),
  Moto B (2.67 s, 2.00 m), Ped C (2.11 s, 3.06 m), Bike F separating (t* = 0).
- Edge counts on the reference scene: 14 (radius 20 m), 14 (k-NN, k = 2),
  16 (future closeness), 36 (all within 50 m).
- Hungarian on the 3 × 3 example: optimal total 7 (greedy would give 12).
- Attention weights into each receiver sum to 1.
- Message-passing toy example: You = [0.94, 0.56] after two layers.

---

## 22. Things to verify before relying on them

| Item | How to verify |
|---|---|
| CARLA → right-handed conversion signs | Unit test with a spawned actor at a known left offset |
| Rider vs motorcycle semantic tags in instance masks | Render one frame, inspect tags on ego pixels |
| Map-placed parked vehicles disabled | Audit identity check: no unannotated vehicle pixels |
| CARLA recorder replay fidelity | `replay_check.py` on 3 scenes |
| Collision sensor with a kinematically posed ego (option A′) | One-scene test before adopting A′ |
| Qwen-Drive: where calibrations are used (lift and BEV cross-attention) | Read the official code; list every projection call |
| Qwen-Drive: number of object queries, released weights and licence | Official repository and model card |
| 360_object_tracking sub-image layout and YOLO version | Read the repository code and requirements |
| GoPro horizon levelling: roll only, or also pitch | Inspect footage on a slope |
| nuScenes camera layout and FOVs used for `nuscenes6` | nuScenes devkit calibration files |
