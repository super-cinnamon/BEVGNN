#!/usr/bin/env bash
# setup.sh: prepare the repository on a new machine: code, environments, weights.
#
# Steps (each one is skipped when already done, so the script can be re-run):
#   1. checks: uv, git, an NVIDIA GPU, the CUDA toolkit, gcc-12 and gcc-9;
#   2. submodules: external/Qwen-Drive-1.0 and external/360_object_tracking (recursive);
#   3. main environment .venv (Python 3.12, torch 2.8 + CUDA 12.6, Qwen-Drive, PyG, wandb);
#   4. tracker environment .venv-tracker (Python 3.10, torch 1.12 + CUDA 11.3, detectron2,
#      ultralytics), its `conda run` shim, the re-identification checkpoint and yolo12n.pt;
#   5. Qwen-Drive-1.0-4B weights from Hugging Face into weights/qwen_drive_1.0 (about 10 GB;
#      the planner weights are not downloaded);
#   6. compile the Qwen-Drive custom CUDA ops once;
#   7. .env check (WANDB_TOKEN for experiment tracking) and the CPU test suite.
#
# Usage:
#   scripts/shell/setup.sh                 # everything
#   scripts/shell/setup.sh --skip-tracker  # no tracker environment (oracle graphs only)
#   scripts/shell/setup.sh --skip-weights --skip-tests
#
# Needs: uv (https://docs.astral.sh/uv/), git, internet access, about 30 GB of disk.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SKIP_TRACKER=0 SKIP_WEIGHTS=0 SKIP_TESTS=0 SKIP_OPS=0
for arg in "$@"; do
  case "$arg" in
    --skip-tracker) SKIP_TRACKER=1 ;;
    --skip-weights) SKIP_WEIGHTS=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --skip-ops) SKIP_OPS=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) die "unknown argument $arg" ;;
  esac
done

# Pinned versions (the ones this pipeline was run with).
TORCH_MAIN="torch==2.8.0 torchvision==0.23.0"
TORCH_MAIN_INDEX="https://download.pytorch.org/whl/cu126"
TORCH_TRACKER="torch==1.12.1+cu113 torchvision==0.13.1+cu113"
TORCH_TRACKER_INDEX="https://download.pytorch.org/whl/cu113"
QWEN_DRIVE_HF="Qwen/Qwen-Drive-1.0-4B"
REID_GDRIVE_ID="1_qwTWdzT9dWNudpusgKavj_4elGgbkUN"   # deep_sort ckpt.t7 (360_object_tracking README)

# 1. Checks -----------------------------------------------------------------------------
log "1/7 checks"
command -v uv >/dev/null || die "uv is not installed: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v git >/dev/null || die "git is not installed"
command -v nvidia-smi >/dev/null || log "warning: no nvidia-smi; perception (Stage 1/2) needs an NVIDIA GPU"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || log "warning: no nvcc in CUDA_HOME=$CUDA_HOME; the Qwen-Drive ops cannot compile (set CUDA_HOME)"
command -v "$CC" >/dev/null || log "warning: $CC not found; nvcc needs a supported host compiler (set CC/CXX)"
[[ $SKIP_TRACKER == 1 ]] || command -v gcc-9 >/dev/null || log "warning: gcc-9 not found; detectron2 (tracker) is built with it"

# 2. Submodules -------------------------------------------------------------------------
log "2/7 submodules"
git submodule update --init --recursive

# 3. Main environment -------------------------------------------------------------------
log "3/7 main environment (.venv)"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if ! python -c "import torch, torch_geometric, transformers, wandb, ptw_risk, qwen_drive_perception" 2>/dev/null; then
  # shellcheck disable=SC2086
  uv pip install $TORCH_MAIN --index-url "$TORCH_MAIN_INDEX"
  uv pip install "transformers>=5.14.0,<5.15.0" accelerate safetensors pillow "flash-linear-attention>=0.5.1" \
    opencv-python opencv-python-headless matplotlib tqdm torch_geometric numpy scipy pandas pyarrow pyyaml shapely \
    motmetrics pytest peft wandb python-dotenv ninja
  uv pip install -e ".[dev]" --no-deps
  uv pip install -e external/Qwen-Drive-1.0 --no-deps
fi
python -c "import torch; print('main env: torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

# 4. Tracker environment ----------------------------------------------------------------
if [[ $SKIP_TRACKER == 0 ]]; then
  log "4/7 tracker environment (.venv-tracker)"
  TRACKER_REPO=external/360_object_tracking
  if [[ ! -x .venv-tracker/bin/python ]]; then
    uv venv --python 3.10 .venv-tracker
  fi
  if ! .venv-tracker/bin/python -c "import torch, detectron2, ultralytics" 2>/dev/null; then
    # shellcheck disable=SC2086
    uv pip install --python .venv-tracker/bin/python $TORCH_TRACKER \
      matplotlib==3.7.5 motmetrics==1.4.0 numpy==1.24.4 pandas==2.0.3 pycocotools PyYAML==6.0.2 \
      "scikit_learn<1.7" "scipy<1.16" tqdm ultralytics==8.3.161 opencv-python gdown pillow==9.5.0 \
      "setuptools<70" wheel ninja \
      --extra-index-url "$TORCH_TRACKER_INDEX" --index-strategy unsafe-best-match
    # detectron2 from the tracker's submodule, CPU ops (the tracker only needs its NMS / config),
    # compiled with gcc-9 for torch 1.12.
    (cd "$TRACKER_REPO/detectron2" && rm -rf build && \
      CC=gcc-9 CXX=g++-9 CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 MAX_JOBS="$(nproc)" \
      uv pip install --python "$REPO_ROOT/.venv-tracker/bin/python" --no-build-isolation -e .)
  fi
  # `conda run -n ptw_tracker <cmd>` stand-in when conda is not installed.
  if ! command -v conda >/dev/null 2>&1; then
    mkdir -p .venv-tracker/conda-shim
    cat > .venv-tracker/conda-shim/conda <<'EOF'
#!/usr/bin/env bash
# Local stand-in for `conda run [--no-capture-output] -n <env> <cmd> ...` (no conda on this
# machine): runs <cmd> with ../bin of this folder first on PATH. The env name is ignored.
set -euo pipefail
[[ "${1:-}" == "run" ]] || { echo "conda shim: only 'run' is supported" >&2; exit 2; }
shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-capture-output|--live-stream) shift ;;
    -n|--name) shift 2 ;;
    *) break ;;
  esac
done
VENV_BIN="$(cd "$(dirname "${BASH_SOURCE[0]}")/../bin" && pwd)"
export PATH="$VENV_BIN:$PATH" VIRTUAL_ENV="$(dirname "$VENV_BIN")"
exec "$@"
EOF
    chmod +x .venv-tracker/conda-shim/conda
  fi
  # Re-identification checkpoint and the tracker's default detector.
  CKPT="$TRACKER_REPO/deep_sort/deep/checkpoint/ckpt.t7"
  if [[ ! -s "$CKPT" ]]; then
    mkdir -p "$(dirname "$CKPT")"
    .venv-tracker/bin/gdown "https://drive.google.com/uc?export=download&id=$REID_GDRIVE_ID" -O "$CKPT"
  fi
  if [[ ! -s "$TRACKER_REPO/yolo12n.pt" ]]; then
    (cd "$TRACKER_REPO" && "$REPO_ROOT/.venv-tracker/bin/python" -c "from ultralytics import YOLO; YOLO('yolo12n.pt')")
  fi
  .venv-tracker/bin/python -c "import torch, detectron2, ultralytics; print('tracker env: torch', torch.__version__)"
else
  log "4/7 tracker environment skipped"
fi

# 5. Qwen-Drive weights -----------------------------------------------------------------
if [[ $SKIP_WEIGHTS == 0 ]]; then
  log "5/7 Qwen-Drive weights"
  WEIGHTS_DIR="$(paths_get qwen_drive_checkpoint)"
  if [[ ! -s "$WEIGHTS_DIR/model.safetensors" ]]; then
    uv tool run --from huggingface_hub hf download "$QWEN_DRIVE_HF" --local-dir "$WEIGHTS_DIR" \
      --exclude "planner-sft/*" "planner-rl/*"
  fi
  du -sh "$WEIGHTS_DIR"
else
  log "5/7 weights skipped"
fi

# 6. Custom CUDA ops --------------------------------------------------------------------
if [[ $SKIP_OPS == 0 ]] && python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  log "6/7 compiling the Qwen-Drive CUDA ops (first time: a few minutes)"
  python - <<'EOF'
import qwen_drive_perception.ops as ops
for name in ("_load_ms_deform_attn_bf16", "_load_voxel_pool"):
    getattr(ops, name)()
    print("built", name[len("_load_"):])
EOF
else
  log "6/7 ops not compiled (no GPU or --skip-ops); they compile on first use"
fi

# 7. Secrets and tests ------------------------------------------------------------------
log "7/7 final checks"
if [[ -f .env ]] && grep -q '^WANDB_TOKEN=' .env; then
  log ".env has WANDB_TOKEN: wandb tracking is on"
else
  log "no WANDB_TOKEN in .env: add a line WANDB_TOKEN=<your key> to track runs in wandb,"
  log "or set mode: disabled in configs/logging/wandb.yaml"
fi
if [[ $SKIP_TESTS == 0 ]]; then
  python -m pytest -q -p no:warnings tests
fi
log "setup done. Next: scripts/shell/prep_dataset.sh"
