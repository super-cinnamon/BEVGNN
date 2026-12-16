#!/usr/bin/env bash
# evaluate.sh: benchmark the Stage 3 runs listed in a benchmark config on the test split.
#
# Writes <runs_root>/<report_dir>/report.md and CSVs: ego-centred pair metrics (pairs with the
# ego, near the ego; in-graph and end-to-end), pair and scene metrics overall and per scenario.
#
# Usage:
#   scripts/shell/evaluate.sh --benchmark eval/benchmark_nucarla_test1.yaml [--gpu 0]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BENCHMARK="eval/benchmark.yaml" GPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done

LOG_DIR="$(paths_get runs_root)/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/evaluate_$(basename "$BENCHMARK" .yaml)_$(date +%Y%m%d_%H%M%S).log"
log "benchmark $BENCHMARK; log: $LOG"
CUDA_VISIBLE_DEVICES="$GPU" python scripts/evaluate.py --benchmark "$BENCHMARK" > "$LOG" 2>&1 || die "benchmark failed, see $LOG"
REPORT="$(grep -oE "wrote benchmark report [^ ]+" "$LOG" | tail -1 | cut -d' ' -f4)"
log "report: $REPORT"
[[ -z "$REPORT" ]] || sed -n '/## ego_pairs/,/## pairs/p' "$REPORT" | head -20
