#!/usr/bin/env bash
# stage3.sh: Stage 3, GNN risk model training on the Stage 2 graphs (then, optionally, the benchmark).
#
# The training config (configs/training/...) names the graphs to read (format, model_ver,
# edge_rule) and the run name; train / val come from <data_root>/splits.json. Early stopping
# on val, best checkpoint in runs/<run_name>/best.pt, everything in one wandb run (losses,
# val AP incl. ego / near-ego slices, PR curves, graph drawings). Minutes per run.
#
# Usage:
#   scripts/shell/stage3.sh --config training/stage3_nucarla_test1_long.yaml --heads model/heads_prior_all.yaml
#   scripts/shell/stage3.sh --config training/stage3.yaml --benchmark eval/benchmark.yaml
#   options:
#   --config FILE     training config, relative to configs/ (required)
#   --heads FILE      heads / loss config (default model/heads.yaml; model/heads_prior_all.yaml =
#                     physics prior, the best setting so far)
#   --gnn FILE        GNN config (default model/gnn.yaml)
#   --gpu N           GPU index (default 0)
#   --benchmark FILE  run the benchmark afterwards (add the run to that file's entries first)
#   --no-wandb        no experiment tracking
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIG="" HEADS="model/heads.yaml" GNN="model/gnn.yaml" GPU=0 BENCHMARK="" WANDB_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --heads) HEADS="$2"; shift 2 ;;
    --gnn) GNN="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --no-wandb) WANDB_ARGS=(--wandb none); shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) die "unknown argument $1" ;;
  esac
done
[[ -n "$CONFIG" ]] || die "--config is required (e.g. training/stage3.yaml)"

# Check that the graphs the config points at exist before training.
python - "$CONFIG" <<'EOF' || die "graphs missing: run scripts/shell/stage2.sh first"
import sys
from pathlib import Path
from ptw_risk.common.config import load_paths, load_yaml
cfg, paths = load_yaml(sys.argv[1]), load_paths()
d = Path(paths.graph_root) / cfg["format"] / cfg["model_ver"] / cfg["edge_rule"]
n = len(list(d.glob("*.pt")))
print(f"graphs: {d} ({n} scenes)", file=sys.stderr)
sys.exit(0 if n else 1)
EOF

LOG_DIR="$(paths_get runs_root)/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/stage3_$(basename "$CONFIG" .yaml)_$(date +%Y%m%d_%H%M%S).log"
log "Stage 3: $CONFIG with $HEADS on GPU $GPU; log: $LOG"
set +e +o pipefail
CUDA_VISIBLE_DEVICES="$GPU" python scripts/train_risk.py --config "$CONFIG" --heads "$HEADS" --gnn "$GNN" \
  "${WANDB_ARGS[@]}" 2>&1 | tee "$LOG" | grep --line-buffered -E "stage 3 done|early stopping|wandb: .*View run|Traceback|Error"
STATUS=${PIPESTATUS[0]}
set -e -o pipefail
[[ "$STATUS" == 0 ]] || die "Stage 3 failed, see $LOG"

if [[ -n "$BENCHMARK" ]]; then
  "$(dirname "${BASH_SOURCE[0]}")/evaluate.sh" --benchmark "$BENCHMARK" --gpu "$GPU"
fi
