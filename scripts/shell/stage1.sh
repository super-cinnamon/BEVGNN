#!/usr/bin/env bash
# stage1.sh: Stage 1, perception training (Qwen-Drive BEV blocks; the language model stays frozen).
#
# Resumes automatically when the run dir already holds stage1_last.pt (an interrupted run).
# Trains on the CARLA keyframes of the train split (configs/perception/<config>), logs to
# one wandb run, writes runs/perception/... and publishes the last checkpoint to
# weights/perception/<format>/budget/stage1_last.pt, which Stage 2 loads.
# About 1 h per epoch on one RTX A6000-class GPU for 50 scenes; checkpoints are ~9.5 GB.
#
# Usage:
#   scripts/shell/stage1.sh                                   # equirect, perception/stage1.yaml, GPU 0
#   scripts/shell/stage1.sh --config perception/stage1_nucarla_test1_long.yaml \
#       --init-from runs/perception/stage1/equirect/stage1_last.pt --gpu 1
#   options:
#   --format F        perception format (default equirect)
#   --config FILE     Stage 1 config, relative to configs/ (default perception/stage1.yaml)
#   --init-from FILE  start from these weights (continue a previous run)
#   --run-dir DIR     output folder (default runs/perception/stage1/<format>)
#   --stage 1|1b      1b = LoRA + vision encoder fine-tuning (configs/perception/stage1b.yaml)
#   --gpu N           GPU index (default 0)
#   --no-wandb        no experiment tracking
#   --no-publish      keep the checkpoint in the run dir only (cross-validation folds)
#   --fresh           start from scratch even if the run dir holds a checkpoint (default: resume it,
#                     continuing with the next epoch in the same wandb run)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

FORMAT=equirect CONFIG="" INIT="" RUN_DIR="" STAGE=1 GPU=0 WANDB_ARGS=() PUBLISH_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --format) FORMAT="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --init-from) INIT="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --no-wandb) WANDB_ARGS=(--wandb none); shift ;;
    --no-publish) PUBLISH_ARGS+=(--no-publish); shift ;;
    --fresh) PUBLISH_ARGS+=(--fresh); shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

ARGS=(--format "$FORMAT" --stage "$STAGE" "${WANDB_ARGS[@]}" "${PUBLISH_ARGS[@]}")
[[ -z "$CONFIG" ]] || ARGS+=(--config "$CONFIG")
[[ -z "$INIT" ]] || ARGS+=(--init-from "$INIT")
[[ -z "$RUN_DIR" ]] || ARGS+=(--run-dir "$RUN_DIR")

LOG_DIR="$(paths_get runs_root)/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/stage1_${FORMAT}_$(date +%Y%m%d_%H%M%S).log"
log "Stage $STAGE perception training, format $FORMAT, GPU $GPU; log: $LOG"
FREE_GB="$(df -BG --output=avail . | tail -1 | tr -dc '0-9')"
[[ "$FREE_GB" -ge 25 ]] || log "warning: only ${FREE_GB} GB free; each Stage 1 checkpoint is ~9.5 GB"

set +e +o pipefail
CUDA_VISIBLE_DEVICES="$GPU" python scripts/train_perception.py "${ARGS[@]}" 2>&1 | tee "$LOG" \
  | grep --line-buffered -E "epoch [0-9]+:|viz (start|epoch)|resuming|kept Stage 1|wandb: .*View run|Traceback|Error"
STATUS=${PIPESTATUS[0]}
set -e -o pipefail
[[ "$STATUS" == 0 ]] || die "Stage 1 failed, see $LOG"
log "Stage 1 done. Next: scripts/shell/stage2.sh --model-version <name for this checkpoint>"
