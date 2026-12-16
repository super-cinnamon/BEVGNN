#!/usr/bin/env bash
# prep_dataset.sh: turn generated CARLA scenes into the dataset every training stage reads.
#
# Steps:
#   1. import (nucarla source only): copy/convert the nucarla scenes into <raw_root>;
#   2. export: <raw_root> -> <data_root> (nuScenes-style tables, extension tables, images,
#      BEV maps, splits.json);
#   3. labels: action and pair-risk tables;
#   4. audit: runs/audit/table.md (stops on a blocker; failures are printed, not fatal);
#   5. formats: the perception input views (equirect by default; the tracker always needs it);
#   6. scenario_types.json: {scene: scenario type}, for per-scenario benchmark results.
# Paths come from configs/paths.yaml (raw_root, data_root): edit it first.
#
# Usage:
#   # nucarla scenes, with a fixed split file (all its scenes are imported):
#   scripts/shell/prep_dataset.sh --source <nucarla>/data/v11 --splits <dataset>/splits.json
#   # generator output already in <raw_root>, split rule of configs/dataset/splits.yaml:
#   scripts/shell/prep_dataset.sh
#   # options:
#   --splits FILE        fixed splits.json {train, val, test} used instead of the split rule
#   --formats "equirect nuscenes6 cube4 wide4"   formats to build (default: equirect)
#   --scenes "a b c"     only these scenes (default: all of --splits, else all of --source, else all of <raw_root>)
#   --skip-import / --skip-export / --skip-formats   re-run only later steps
#   --force-audit        continue even if the audit reports blockers
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SOURCE="" SPLITS="" FORMATS="equirect" SCENES="" SKIP_IMPORT=0 SKIP_EXPORT=0 SKIP_FORMATS=0 FORCE_AUDIT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --splits) SPLITS="$(realpath "$2")"; shift 2 ;;
    --formats) FORMATS="$2"; shift 2 ;;
    --scenes) SCENES="$2"; shift 2 ;;
    --skip-import) SKIP_IMPORT=1; shift ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    --skip-formats) SKIP_FORMATS=1; shift ;;
    --force-audit) FORCE_AUDIT=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

DATA_ROOT="$(paths_get data_root)"
RAW_ROOT="$(paths_get raw_root)"
LOG_DIR="$(paths_get runs_root)/logs/prep_dataset"
mkdir -p "$LOG_DIR"
log "raw_root=$RAW_ROOT data_root=$DATA_ROOT logs in $LOG_DIR"

# A fixed split file goes through a copy of configs/dataset/splits.yaml pointing at it.
SPLITS_CFG="dataset/splits.yaml"
if [[ -n "$SPLITS" ]]; then
  [[ -f "$SPLITS" ]] || die "no splits file $SPLITS"
  SPLITS_CFG="$LOG_DIR/splits_config.yaml"
  sed "s#^fixed_splits_file:.*#fixed_splits_file: $SPLITS#" configs/dataset/splits.yaml > "$SPLITS_CFG"
  [[ -n "$SCENES" ]] || SCENES="$(scenes_of_splits "$SPLITS" | paste -sd' ' -)"
fi
SCENE_ARGS=()
[[ -z "$SCENES" ]] || read -r -a SCENE_ARGS <<< "$SCENES"

# 1. Import (nucarla) -------------------------------------------------------------------
if [[ -n "$SOURCE" && $SKIP_IMPORT == 0 ]]; then
  log "1/6 importing nucarla scenes from $SOURCE"
  if [[ ${#SCENE_ARGS[@]} -eq 0 ]]; then  # no --splits / --scenes: every scene of the source
    mapfile -t SCENE_ARGS < <(ls "$SOURCE/scenes")
    [[ ${#SCENE_ARGS[@]} -gt 0 ]] || die "no scenes in $SOURCE/scenes"
    log "importing all ${#SCENE_ARGS[@]} scenes of $SOURCE"
  fi
  python scripts/import_nucarla.py --source "$SOURCE" --scenes "${SCENE_ARGS[@]}" > "$LOG_DIR/import.log" 2>&1 \
    || die "import failed, see $LOG_DIR/import.log"
else
  log "1/6 import skipped (no --source, or --skip-import)"
fi

# 2. Export -----------------------------------------------------------------------------
if [[ $SKIP_EXPORT == 0 ]]; then
  log "2/6 exporting to $DATA_ROOT"
  EXPORT_ARGS=(--splits "$SPLITS_CFG")
  [[ ${#SCENE_ARGS[@]} -eq 0 ]] || EXPORT_ARGS+=(--scenes "${SCENE_ARGS[@]}")
  python scripts/export.py "${EXPORT_ARGS[@]}" > "$LOG_DIR/export.log" 2>&1 || die "export failed, see $LOG_DIR/export.log"
fi

# 3. Labels -----------------------------------------------------------------------------
log "3/6 deriving labels"
python scripts/derive_labels.py > "$LOG_DIR/labels.log" 2>&1 || die "labels failed, see $LOG_DIR/labels.log"

# 4. Audit ------------------------------------------------------------------------------
log "4/6 auditing"
python scripts/audit.py --splits "$SPLITS_CFG" > "$LOG_DIR/audit.log" 2>&1 || die "audit failed, see $LOG_DIR/audit.log"
AUDIT_TABLE="$(paths_get runs_root)/audit/table.md"
log "$(grep -m1 '^Summary' "$AUDIT_TABLE" || true)"
if grep -qE '\| fail \|' "$AUDIT_TABLE"; then
  log "audit failures (read them; the pipeline still runs):"
  grep -E '\| fail \|' "$AUDIT_TABLE" | cut -c1-200 >&2 || true
fi
if grep -qE '\| blocker \|' "$AUDIT_TABLE"; then
  grep -E '\| blocker \|' "$AUDIT_TABLE" | cut -c1-200 >&2 || true
  [[ $FORCE_AUDIT == 1 ]] || die "the audit reports blockers ($AUDIT_TABLE); fix them or pass --force-audit"
  log "continuing despite blockers (--force-audit)"
fi

# 5. Formats ----------------------------------------------------------------------------
if [[ $SKIP_FORMATS == 0 ]]; then
  log "5/6 building formats: $FORMATS (budget condition)"
  read -r -a FORMAT_ARGS <<< "$FORMATS"
  python scripts/make_formats.py --formats "${FORMAT_ARGS[@]}" --conditions budget > "$LOG_DIR/formats.log" 2>&1 \
    || die "formats failed, see $LOG_DIR/formats.log"
fi

# 6. Scenario types ---------------------------------------------------------------------
log "6/6 writing scenario_types.json"
python - "$DATA_ROOT" <<'EOF'
import collections, json, sys
from pathlib import Path
root = Path(sys.argv[1])
scenes = json.loads((root / "v2.0" / "scene.json").read_text())
types = {s["name"]: s.get("scenario_type") or "unknown" for s in scenes}
(root / "scenario_types.json").write_text(json.dumps(types, indent=1, sort_keys=True))
splits = json.loads((root / "splits.json").read_text())
print("scenes per split:", {k: len(v) for k, v in splits.items()})
table = {t: {k: sum(types.get(s) == t for s in v) for k, v in splits.items()} for t in sorted(set(types.values()))}
for t, counts in table.items():
    missing = [k for k, n in counts.items() if n == 0]
    print(f"  {t:25s} {counts}" + (f"   <- none in {', '.join(missing)}" if missing else ""))
EOF
log "dataset ready in $DATA_ROOT. Next: scripts/shell/stage1.sh"
