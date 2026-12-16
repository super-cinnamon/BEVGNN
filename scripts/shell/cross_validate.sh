#!/usr/bin/env bash
# cross_validate.sh: K-fold cross-validation of the whole pipeline (Stage 1 -> 2 -> 3, benchmark).
#
# Folds come from scripts/make_cv_splits.py (<data_root>/<cv_dir>/fold<k>.json: train / val =
# held-out fold / test = the fixed test scenes). Per fold k, on one GPU lane:
#   1. Stage 1 on the fold's train scenes (configs/perception/stage1_<name>_<cv_dir>_f<k>.yaml),
#      checkpoint kept in runs/perception/<cv_dir>_f<k>/<format> (not published);
#   2. Stage 2 with that checkpoint for the fold's val + test scenes -> graphs <cv_dir>_f<k>;
#      the val scenes' graphs are linked into <cv_dir>_oof (out-of-fold graphs: each scene's
#      graph comes from the one model that never saw it).
# Folds are shared between the GPU lanes. When all folds are done: Stage 3 per fold on the
# out-of-fold graphs (training/stage3_<name>_<cv_dir>_f<k>.yaml) and on ground-truth graphs
# (..._<cv_dir>_oracle_f<k>.yaml), then the benchmark (eval/benchmark_<name>_<cv_dir>.yaml) on
# the test scenes, each fold's Stage 3 run with its own model's test graphs.
# Finished steps are skipped on a re-run (checkpoint / graph files / best.pt present).
#
# Usage:
#   scripts/shell/cross_validate.sh --name nucarla_test1 --cv-dir cv5 --folds 5 --gpus "0 1"
#   options:
#   --name N         config name part (default nucarla_test1)
#   --cv-dir D       fold folder in data_root (default cv5)
#   --folds K        number of folds (default 5)
#   --gpus "0 1"     one lane per GPU (default "0 1")
#   --format F       perception format (default equirect)
#   --min-free-gb G  stop before a Stage 1 run when less disk is free (default 15)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NAME=nucarla_test1 CV_DIR=cv5 FOLDS=5 GPUS="0 1" FORMAT=equirect MIN_FREE_GB=15
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --cv-dir) CV_DIR="$2"; shift 2 ;;
    --folds) FOLDS="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --format) FORMAT="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done

S="$REPO_ROOT/scripts/shell"
DATA_ROOT="$(paths_get data_root)"
GRAPH_ROOT="$(paths_get graph_root)"
RUNS_ROOT="$(paths_get runs_root)"
RULE=future_closeness
EGO=(--builder graph/builder_ego.yaml --features graph/features_ego.yaml)
QUEUE="$RUNS_ROOT/logs/${CV_DIR}_queue"
mkdir -p "$QUEUE"
for ((k = 0; k < FOLDS; k++)); do [[ -f "$DATA_ROOT/$CV_DIR/fold$k.json" ]] || die "missing $CV_DIR/fold$k.json (run scripts/make_cv_splits.py)"; done

fold_scenes() {  # fold_scenes <k> <split>
  python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" "$DATA_ROOT/$CV_DIR/fold$1.json" "$2"
}

run_fold() {  # run_fold <k> <gpu>
  local k=$1 gpu=$2 run_dir="$RUNS_ROOT/perception/${CV_DIR}_f$1/$FORMAT"
  local ckpt="$run_dir/stage1_last.pt" marker="$run_dir/STAGE1_DONE"
  if [[ ! -f "$marker" ]]; then
    local free; free="$(df -BG --output=avail "$REPO_ROOT" | tail -1 | tr -dc '0-9')"
    [[ "$free" -ge "$MIN_FREE_GB" ]] || die "fold $k: only ${free} GB free (need $MIN_FREE_GB)"
    log "fold $k: Stage 1 on GPU $gpu"
    "$S/stage1.sh" --format "$FORMAT" --config "perception/stage1_${NAME}_${CV_DIR}_f$k.yaml" \
      --run-dir "$run_dir" --gpu "$gpu" --no-publish || die "fold $k: Stage 1 failed"
    touch "$marker"
  fi
  local val test
  val="$(fold_scenes "$k" val)" test="$(fold_scenes "$k" test)"
  log "fold $k: Stage 2 graphs (val + test scenes) on GPU $gpu"
  "$S/stage2.sh" --format "$FORMAT" --model-version "${CV_DIR}_f$k" --checkpoint "$ckpt" "${EGO[@]}" \
    --gpus "$gpu" --scenes "$val $test" || die "fold $k: Stage 2 failed"
  mkdir -p "$GRAPH_ROOT/$FORMAT/${CV_DIR}_oof/$RULE"
  for scene in $val; do
    ln -f "$GRAPH_ROOT/$FORMAT/${CV_DIR}_f$k/$RULE/$scene.pt" "$GRAPH_ROOT/$FORMAT/${CV_DIR}_oof/$RULE/$scene.pt"
  done
  log "fold $k: done"
}

lane() {  # lane <gpu>: take folds from the queue until none is left
  local gpu=$1
  for ((k = 0; k < FOLDS; k++)); do
    mkdir "$QUEUE/fold$k" 2>/dev/null || continue   # atomic claim
    run_fold "$k" "$gpu" || { log "lane GPU $gpu: fold $k failed"; return 1; }
  done
}

rm -rf "$QUEUE"; mkdir -p "$QUEUE"
log "cross-validation $CV_DIR: $FOLDS folds on GPUs $GPUS"
pids=()
for gpu in $GPUS; do lane "$gpu" & pids+=($!); sleep 5; done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ $status == 0 ]] || die "a fold failed; fix it and re-run (finished steps are skipped)"

log "Stage 3 per fold"
gpu_list=($GPUS)
stage3_fold() {  # stage3_fold <config> <gpu>
  local name=$1 gpu=$2
  [[ -s "$RUNS_ROOT/$name/best.pt" && -f "$RUNS_ROOT/$name/STAGE3_DONE" ]] && { log "$name: done already"; return 0; }
  "$S/stage3.sh" --config "training/$name.yaml" --heads model/heads_prior_all.yaml --gpu "$gpu" \
    && touch "$RUNS_ROOT/$name/STAGE3_DONE"
}
for ((k = 0; k < FOLDS; k++)); do
  stage3_fold "stage3_${NAME}_${CV_DIR}_f$k" "${gpu_list[0]}" &
  a=$!
  stage3_fold "stage3_${NAME}_${CV_DIR}_oracle_f$k" "${gpu_list[-1]}" &
  b=$!
  wait $a || die "Stage 3 fold $k failed"
  wait $b || die "Stage 3 oracle fold $k failed"
done

log "benchmark"
"$S/evaluate.sh" --benchmark "eval/benchmark_${NAME}_${CV_DIR}.yaml" --gpu "${gpu_list[0]}"
log "cross-validation done: $RUNS_ROOT/benchmark_${NAME}_${CV_DIR}/"
