# Shared settings for the shell scripts in this folder. Source it, don't run it:
#     source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
#
# Sets REPO_ROOT and moves there, activates the main environment (.venv) when it exists,
# and exports the CUDA build settings the Qwen-Drive custom ops need (they compile on first
# use). Override any of these by exporting them before calling a script:
#   CUDA_HOME             CUDA toolkit used to compile the ops (default /usr/local/cuda-12.3)
#   CC, CXX               host compiler nvcc accepts (default gcc-12 / g++-12)
#   TORCH_CUDA_ARCH_LIST  GPU architecture (default: read from nvidia-smi, e.g. 8.6)
#
# The wandb key is NOT handled here: the Python code reads WANDB_TOKEN from .env itself
# (configs/logging/wandb.yaml).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Main environment.
if [[ -f "$REPO_ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.venv/bin/activate"
fi

# CUDA build settings for the custom ops.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.3}"
export CC="${CC:-gcc-12}" CXX="${CXX:-g++-12}"
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | paste -sd';' -)"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export PATH="$CUDA_HOME/bin:$PATH"

# Stage 2 calls the tracker with `conda run -n ptw_tracker ...`. Without conda, the shim
# written by setup.sh runs the command inside .venv-tracker instead.
if ! command -v conda >/dev/null 2>&1 && [[ -x "$REPO_ROOT/.venv-tracker/conda-shim/conda" ]]; then
  export PATH="$REPO_ROOT/.venv-tracker/conda-shim:$PATH"
fi

# Read a path from configs/paths.yaml (resolved against the repository root).
paths_get() {
  python - "$1" <<'EOF'
import sys
from ptw_risk.common.config import load_paths
print(getattr(load_paths(), sys.argv[1]))
EOF
}

# All scene names of a splits.json (train, val, test), one per line.
scenes_of_splits() {
  python - "$1" <<'EOF'
import json, sys
for names in json.load(open(sys.argv[1])).values():
    print("\n".join(names))
EOF
}
