#!/usr/bin/env bash
# One-shot pod startup for the plantseg-xfer experiment matrix.
#
#   bash scripts/cloud/startup.sh                 # set up only
#   bash scripts/cloud/startup.sh --exp E13       # set up, then run E13 under tmux
#   bash scripts/cloud/startup.sh core            # set up, then run the whole core tier
#
# Idempotent: safe to re-run after a pod restart. It does NOT delete anything.
# Everything it needs is documented in docs/cloud.md; this just encodes it.
#
# Layout assumed (network volume mounted at /workspace):
#   /workspace/plantseg-xfer   repo + runs/            (volume, persistent)
#   /workspace/plantseg        dataset                 (volume, persistent)
#   /root/plantseg-venv        venv                    (container disk: needs chmod)
#   /root/.cache               HF/torch/uv cache       (container disk: needs chmod)
#
# Override any of these via the environment:
#   REPO_DIR, VOLUME_DIR, DATASET_DIR, VENV_DIR, CACHE_HOME, DATASET_TAR, TMUX_SESSION
set -euo pipefail

# --------------------------------------------------------------------- config
REPO_DIR="${REPO_DIR:-/workspace/plantseg-xfer}"
VOLUME_DIR="${VOLUME_DIR:-/workspace}"
DATASET_DIR="${DATASET_DIR:-$VOLUME_DIR/plantseg}"
VENV_DIR="${VENV_DIR:-/root/plantseg-venv}"      # NOT on the volume: fuseblk refuses chmod
CACHE_HOME="${CACHE_HOME:-/root/.cache}"         # NOT on the volume: same reason
DATASET_TAR="${DATASET_TAR:-$VOLUME_DIR/plantseg_dataset.tar}"
DATASET_SHA="${DATASET_SHA:-}"                   # optional: from pack_dataset.sh output
TMUX_SESSION="${TMUX_SESSION:-train}"

# `uv` installs to /root/.local/bin, which is NOT on the non-interactive SSH PATH.
# Without this, every `uv run` fails with "uv: command not found" inside tmux.
export PATH="/root/.local/bin:$PATH"

echo "== plantseg-xfer pod startup =="
echo "repo:    $REPO_DIR"
echo "dataset: $DATASET_DIR"
echo "venv:    $VENV_DIR"
echo "cache:   $CACHE_HOME"

# ------------------------------------------------------------- 1. the dataset
if [[ -d "$DATASET_DIR/images" && -d "$DATASET_DIR/annotations" ]]; then
  echo "dataset already present at $DATASET_DIR"
elif [[ -f "$DATASET_TAR" ]]; then
  if [[ -n "$DATASET_SHA" ]]; then
    got="$(sha256sum "$DATASET_TAR" | awk '{print $1}')"
    [[ "$got" == "$DATASET_SHA" ]] || { echo "FAIL: dataset sha256 mismatch" >&2; exit 1; }
    echo "dataset tarball sha256 OK"
  fi
  echo "extracting $DATASET_TAR -> $VOLUME_DIR"
  tar -xf "$DATASET_TAR" -C "$VOLUME_DIR"
else
  echo "FAIL: no dataset at $DATASET_DIR and no tarball at $DATASET_TAR" >&2
  echo "      upload it first (see docs/cloud.md section 3)." >&2
  exit 1
fi
# macOS AppleDouble sidecars, if the tar predates the pack_dataset.sh fix
find "$DATASET_DIR" -name '._*' -delete 2>/dev/null || true

# ------------------------------------------------------------------ 2. the repo
[[ -d "$REPO_DIR" ]] || { echo "FAIL: repo not found at $REPO_DIR" >&2; exit 1; }
cd "$REPO_DIR"

# ---------------------------------------------------- 3. environment for bootstrap
# These are read by bootstrap.sh; it also writes them into .cloud_env, which every
# later `uv run` in run_matrix.sh sources.
export PLANTSEG_ROOT="$DATASET_DIR"
export VENV_DIR
export CACHE_HOME
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ------------------------------------------------------------- 4. bootstrap
# GPU check, install uv, build venv, verify CUDA, freeze environment.lock,
# verify the dataset, verify the frozen pre-registration, run the test suite.
bash scripts/cloud/bootstrap.sh

# bootstrap wrote .cloud_env -- source it so this shell matches the runner
# shellcheck disable=SC1091
[[ -f .cloud_env ]] && source .cloud_env

# --------------------------------------------------------- 5. pre-flight checks
uv run python scripts/04_preregister.py --verify
uv run python scripts/08_measure.py --usd-per-hour "${USD_PER_HOUR:-0.79}" || true

echo
echo "setup complete. Suggested next steps:"
echo "  bash scripts/cloud/run_matrix.sh core --dry-run     # list without spending"
echo "  bash scripts/cloud/run_matrix.sh core --exp E13     # run one phase"
echo

# --------------------------------------------------------- 6. optional launch
if [[ $# -gt 0 ]]; then
  TIER="$1"; shift
  ARGS=("$TIER" "$@")
  echo "launching in tmux session '$TMUX_SESSION': run_matrix.sh ${ARGS[*]}"
  if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    echo "tmux session '$TMUX_SESSION' already exists; attaching is left to you:"
    echo "  tmux attach -t $TMUX_SESSION"
    exit 0
  fi
  # Launch a login-ish shell inside tmux with PATH + .cloud_env already set, so a
  # disconnect cannot kill the job and the job sees uv on PATH.
  tmux new-session -d -s "$TMUX_SESSION" \
    "export PATH=/root/.local/bin:\$PATH; cd '$REPO_DIR'; source .cloud_env; \
     bash scripts/cloud/run_matrix.sh ${ARGS[*]} 2>&1 | tee runs/_logs/matrix_${TIER}.log"
  echo "started. attach with: tmux attach -t $TMUX_SESSION"
  echo "watch with:          tail -f runs/_logs/matrix_${TIER}.log"
fi
