#!/usr/bin/env bash
# Prepare a fresh GPU pod (RunPod / Lambda / Vast / any CUDA box) to run this project.
#
#   bash scripts/cloud/bootstrap.sh
#
# Idempotent: safe to re-run after a pod restart. It does NOT train anything.
# Steps: check GPU -> install uv -> build the venv -> verify CUDA -> locate the
# dataset -> verify the frozen pre-registration -> run the test suite.
#
# Environment variables:
#   PLANTSEG_ROOT   dataset location (default: <repo>/plantseg)
#   TORCH_INDEX     optional explicit wheel index, e.g.
#                   https://download.pytorch.org/whl/cu124
#                   (usually unnecessary: on Linux the default PyPI torch wheel
#                    already bundles CUDA)
#   SKIP_TESTS=1    skip the pytest run
#   REFRESH_LOCK=1  re-resolve dependencies instead of installing from
#                   artifacts/environment.lock (see plantseg_xfer.environment)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "== plantseg-xfer cloud bootstrap =="
echo "repo: $REPO_ROOT"

# --------------------------------------------------------------------- 1. GPU
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found -- this does not look like a GPU pod." >&2
fi

# ----------------------------------------------------------------------- 2. uv
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv $(uv --version)"

# --------------------------------------------------------------- 3. venv+deps
# uv preserves file metadata (chmod/chown) as it installs, and a network volume
# does not always permit that -- building the venv inside /workspace fails with
# "Operation not permitted". Keep the venv on the container's local disk and
# symlink it into the repo so `uv run` still finds it. Defaults to the normal
# in-repo .venv, so a plain local install is unaffected.
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
# `uv venv` errors when the target already exists (uv >= 0.13; older versions
# were a no-op), which breaks the idempotency the docs promise -- a second
# bootstrap, or a pre-created venv, would abort here. Reuse what exists; the
# install below reconciles the packages.
if [[ -d "$VENV_DIR" ]]; then
  echo "venv exists: $VENV_DIR (reusing)"
else
  uv venv --python 3.11 "$VENV_DIR"
fi
if [[ "$VENV_DIR" != "$REPO_ROOT/.venv" ]]; then
  rm -rf "$REPO_ROOT/.venv"
  ln -sfn "$VENV_DIR" "$REPO_ROOT/.venv"
  echo "venv: $VENV_DIR (symlinked as $REPO_ROOT/.venv)"
fi

# Install *from* the frozen environment when it was produced on this same OS,
# so a pod restarted halfway through the matrix cannot silently resolve a newer
# torch and make runs 1-20 incomparable with runs 21-48. The lock is a pip
# constraints file, so pyproject.toml stays the source of truth for *what* is
# needed and the lock only fixes *which versions*.
LOCK="$REPO_ROOT/artifacts/environment.lock"
HOST_PLATFORM="$(uname -s | tr '[:upper:]' '[:lower:]')"
USE_LOCK=0
if [[ -f "$LOCK" && "${REFRESH_LOCK:-0}" != "1" ]] \
   && grep -q "^# platform: ${HOST_PLATFORM}$" "$LOCK"; then
  USE_LOCK=1
fi

if [[ -n "${TORCH_INDEX:-}" ]]; then
  echo "installing torch from $TORCH_INDEX"
  uv pip install torch torchvision --index-url "$TORCH_INDEX"
fi

if [[ "$USE_LOCK" -eq 1 ]]; then
  echo "installing from frozen environment: $LOCK"
  uv pip install -e ".[dev,torch]" -c "$LOCK"
else
  uv pip install -e ".[dev,torch]"
fi

# ------------------------------------------------------------------ 4. verify CUDA
uv run python - <<'PY'
import sys
import torch

print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit("FAIL: no CUDA device visible -- check the pod image and driver")
name = torch.cuda.get_device_name(0)
free, total = torch.cuda.mem_get_info()
print(f"device: {name} | {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
PY

# ------------------------------------------------- 4b. record the environment
# Writes artifacts/environment.lock: python, torch, CUDA, GPU, driver and every
# pinned dependency. This is the evidence the thesis reports, and the file that
# future bootstraps install from. Always refreshed, so the facts stay current.
uv run python scripts/10_freeze_env.py

# -------------------------------------------------------------------- 5. dataset
ROOT="${PLANTSEG_ROOT:-$REPO_ROOT/plantseg}"
# Keep the pretrained-weight cache on the persistent volume so a restarted pod
# does not re-download ImageNet weights. Defaults to <repo>/.cache when there is
# no /workspace volume.
# Keep the pretrained-weight cache on the CONTAINER disk, not the persistent
# volume. huggingface_hub chmods each file as it finalises a download, and a
# network volume (fuseblk) refuses that -- the download then wedges forever with
# the process asleep at ~5% CPU and no error beyond a warning. Re-downloading
# after a pod restart costs a couple of minutes; a wedged run costs hours.
if [[ -z "${CACHE_HOME:-}" ]]; then
  CACHE_HOME="$HOME/.cache"
fi
if [[ ! -d "$ROOT/images" || ! -d "$ROOT/annotations" ]]; then
  cat >&2 <<EOF
FAIL: dataset not found at $ROOT
  expected $ROOT/{images,annotations}/ and $ROOT/Metadata.csv
  upload it (see docs/cloud.md) or set PLANTSEG_ROOT.
EOF
  exit 1
fi
N_IMAGES="$(find "$ROOT/images" -type f \( -name '*.jpg' -o -name '*.jpeg' -o -name '*.png' \) | wc -l | tr -d ' ')"
echo "dataset: $ROOT ($N_IMAGES images)"
if [[ "$N_IMAGES" -lt 7000 ]]; then
  echo "WARNING: expected ~7774 images; the upload may be incomplete." >&2
fi

cat > "$REPO_ROOT/.cloud_env" <<EOF
# written by scripts/cloud/bootstrap.sh -- sourced by the cloud scripts
export PLANTSEG_ROOT="$ROOT"
export HF_HOME="${CACHE_HOME:-$REPO_ROOT/.cache}/huggingface"
export TORCH_HOME="${CACHE_HOME:-$REPO_ROOT/.cache}/torch"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
echo "wrote $REPO_ROOT/.cloud_env"
# shellcheck disable=SC1091
source "$REPO_ROOT/.cloud_env"
mkdir -p "$HF_HOME" "$TORCH_HOME"
echo "weight cache: $HF_HOME"

# ------------------------------------------------------- 6. frozen inputs intact
uv run python scripts/04_preregister.py --verify

# ------------------------------------------------------------------- 7. tests
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
  uv run pytest
fi

cat <<'EOF'

bootstrap complete. Next:
  bash scripts/cloud/run_matrix.sh core          # or: recommended / full
  uv run python scripts/07_report_runs.py        # watch progress
Tip: run under tmux/nohup so a disconnect does not kill the job.
EOF
