#!/usr/bin/env bash
# stage2.sh: Stage 2, caches and scene graphs for every scene, split over GPUs.
#
# Per scene: frozen perception (the published Stage 1 checkpoint), 360 tracking (tracker
# environment), detection <-> track <-> ground-truth matching, then one graph file per edge
# rule: <graph_root>/<format>/<model_version>/<rule>/<scene>.pt. With --oracle the graphs are
# built from ground-truth agents instead (no GPU, seconds per scene): the ceiling for Stage 3.
# Scenes whose graphs already exist are skipped (--force rebuilds them). The perception cache
# (~0.7 GB per scene) is deleted once a scene's graphs are written (--keep-cache keeps it).
# About 4 min per scene per GPU with perception.
#
# Usage:
#   scripts/shell/stage2.sh --model-version stage1_ft_long_ego --gpus "0 1" \
#       --builder graph/builder_ego.yaml --features graph/features_ego.yaml
#   scripts/shell/stage2.sh --oracle --model-version oracle_gt_ego \
#       --builder graph/builder_ego.yaml --features graph/features_ego.yaml
#   options:
#   --format F            perception format (default equirect)
#   --model-version NAME  graph / cache sub-folder; name it after the Stage 1 checkpoint (required)
#   --edge-rules "a b"    edge rules (default future_closeness)
#   --builder FILE        graph builder config (default graph/builder.yaml)
#   --features FILE       graph features config (default graph/features.yaml)
#   --oracle              ground-truth graphs
#   --gpus "0 1"          one worker per GPU (default "0"); with --oracle: number of workers = count
#   --scenes "a b" | --splits FILE   scenes (default: all of <data_root>/splits.json)
#   --checkpoint FILE     Stage 1 checkpoint to use instead of the published one (cross-validation folds)
#   --keep-cache / --force
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

FORMAT=equirect MODEL_VERSION="" RULES="future_closeness" BUILDER="graph/builder.yaml" FEATURES="graph/features.yaml"
ORACLE=0 GPUS="0" SCENES="" SPLITS="" KEEP_CACHE=0 FORCE=0 CHECKPOINT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --format) FORMAT="$2"; shift 2 ;;
    --model-version) MODEL_VERSION="$2"; shift 2 ;;
    --edge-rules) RULES="$2"; shift 2 ;;
    --builder) BUILDER="$2"; shift 2 ;;
    --features) FEATURES="$2"; shift 2 ;;
    --oracle) ORACLE=1; shift ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --scenes) SCENES="$2"; shift 2 ;;
    --splits) SPLITS="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --keep-cache) KEEP_CACHE=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done
[[ -n "$MODEL_VERSION" ]] || die "--model-version is required (e.g. stage1_ft_long_ego, or oracle_gt_ego with --oracle)"

DATA_ROOT="$(paths_get data_root)"; GRAPH_ROOT="$(paths_get graph_root)"; CACHE_ROOT="$(paths_get cache_root)"
[[ -n "$SPLITS" ]] || SPLITS="$DATA_ROOT/splits.json"
[[ -n "$SCENES" ]] || SCENES="$(scenes_of_splits "$SPLITS" | paste -sd' ' -)"
read -r -a ALL_SCENES <<< "$SCENES"
read -r -a RULE_LIST <<< "$RULES"
read -r -a GPU_LIST <<< "$GPUS"

# Scenes still to build: those missing a graph file for any edge rule.
TODO=()
for scene in "${ALL_SCENES[@]}"; do
  done_all=1
  for rule in "${RULE_LIST[@]}"; do
    [[ -s "$GRAPH_ROOT/$FORMAT/$MODEL_VERSION/$rule/$scene.pt" ]] || done_all=0
  done
  [[ $FORCE == 0 && $done_all == 1 ]] || TODO+=("$scene")
done
LOG_DIR="$(paths_get runs_root)/logs/stage2_${FORMAT}_${MODEL_VERSION}"
mkdir -p "$LOG_DIR"
log "Stage 2 $( [[ $ORACLE == 1 ]] && echo '(oracle) ')$FORMAT/$MODEL_VERSION: ${#TODO[@]} of ${#ALL_SCENES[@]} scenes to build on ${#GPU_LIST[@]} worker(s); logs in $LOG_DIR"
[[ ${#TODO[@]} -gt 0 ]] || { log "nothing to do"; exit 0; }
if [[ $ORACLE == 0 && -n "$CHECKPOINT" ]]; then
  [[ -s "$CHECKPOINT" ]] || die "Stage 1 checkpoint not found: $CHECKPOINT"
  export PTW_STAGE1_CHECKPOINT="$(realpath "$CHECKPOINT")"   # read by perception/run_stage1.py
  log "Stage 1 checkpoint: $PTW_STAGE1_CHECKPOINT"
elif [[ $ORACLE == 0 ]]; then
  [[ -s "$(paths_get weights_root)/perception/$FORMAT/budget/stage1_last.pt" ]] \
    || log "warning: no Stage 1 checkpoint for $FORMAT: perception runs zero-shot only if allow_missing_stage1 is true"
fi

worker() {  # worker <index> <gpu>
  local index=$1 gpu=$2 n=${#GPU_LIST[@]} wlog="$LOG_DIR/worker_$1.log"
  for ((k = index; k < ${#TODO[@]}; k += n)); do
    local scene=${TODO[$k]}
    echo "=== $scene $(date +%T)" >> "$wlog"
    local args=(--format "$FORMAT" --model-version "$MODEL_VERSION" --edge-rules "${RULE_LIST[@]}"
                --builder "$BUILDER" --features "$FEATURES" --scenes "$scene")
    [[ $ORACLE == 0 ]] || args+=(--oracle)
    if CUDA_VISIBLE_DEVICES="$( [[ $ORACLE == 1 ]] && echo "" || echo "$gpu")" \
        python scripts/build_cache.py "${args[@]}" >> "$wlog" 2>&1; then
      grep -h "graph recall of risky pairs \[$scene" "$wlog" | tail -n "${#RULE_LIST[@]}" | sed 's/.*graph recall/  graph recall/' >&2 || true
    else
      log "FAILED: $scene (see $wlog)"
    fi
    [[ $KEEP_CACHE == 1 ]] || rm -f "$CACHE_ROOT/$FORMAT/$MODEL_VERSION/$scene.pt"
  done
}

for i in "${!GPU_LIST[@]}"; do
  worker "$i" "${GPU_LIST[$i]}" &
done
wait

# Summary: graphs present and mean graph recall of risky pairs per rule.
for rule in "${RULE_LIST[@]}"; do
  n=$(ls "$GRAPH_ROOT/$FORMAT/$MODEL_VERSION/$rule" 2>/dev/null | wc -l)
  mean=$(cat "$LOG_DIR"/worker_*.log | grep -oE "/$rule\]: [0-9.]+" | LC_ALL=C awk '{s+=$2; n++} END {if (n) printf "%.3f", s/n; else print "n/a"}')
  log "$rule: $n graph files; mean graph recall of risky pairs (scenes built now) $mean"
done
log "Stage 2 done. Next: scripts/shell/stage3.sh with model_ver: $MODEL_VERSION in the training config"
