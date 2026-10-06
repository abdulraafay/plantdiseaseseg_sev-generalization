#!/usr/bin/env bash
# Run a tier of the experiment matrix on a GPU pod, skipping finished runs.
#
#   bash scripts/cloud/run_matrix.sh core
#   bash scripts/cloud/run_matrix.sh core --exp E1,E2,E3      # one phase at a time
#   bash scripts/cloud/run_matrix.sh recommended --exp E5 --dry-run
#
# Safe to re-run: a run whose runs/<id>/status.json says "done" is skipped, and
# a run that was interrupted resumes from its last checkpoint. That is the whole
# interruption-recovery story -- if the pod dies, restart it and run this again.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
[[ -f .cloud_env ]] && source .cloud_env

TIER="core"
EXP=""
DRY_RUN=0
EVAL=1
# Dataloader workers. Measured on the L40S: 8 workers -> 115 ms/iter, 32 -> 69,
# 64 -> 76 (contention). This is a throughput knob only; it cannot change what
# the model sees, so it is safe to set here rather than in the frozen configs.
NUM_WORKERS="${NUM_WORKERS:-32}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    core|recommended|full) TIER="$1"; shift ;;
    --exp) EXP="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-eval) EVAL=0; shift ;;
    --workers) NUM_WORKERS="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

run_py() { uv run python "$@"; }

# Fail fast if the frozen inputs are not the registered ones.
run_py scripts/04_preregister.py --verify

LIST_ARGS=(--list --tier "$TIER" --status ready)
[[ -n "$EXP" ]] && LIST_ARGS+=(--exp "$EXP")

RUNS=()
while IFS= read -r line; do
  [[ -n "$line" ]] && RUNS+=("$line")
done < <(run_py scripts/06_make_configs.py "${LIST_ARGS[@]}")

if [[ ${#RUNS[@]} -eq 0 ]]; then
  echo "no runs match tier=$TIER exp=${EXP:-*}" >&2
  exit 1
fi

mkdir -p runs/_logs
echo "tier=$TIER  exp=${EXP:-all}  runs=${#RUNS[@]}  dry_run=$DRY_RUN"
run_py scripts/06_make_configs.py --plan-only --tier "$TIER" | sed 's/^/  /'
echo

RAN=0
SKIPPED=0
FAILED=()
STARTED_AT=$(date +%s)

for RID in "${RUNS[@]}"; do
  STATUS="runs/$RID/status.json"
  if [[ -f "$STATUS" ]] && grep -q '"state": "done"' "$STATUS"; then
    echo "SKIP (done)   $RID"
    SKIPPED=$((SKIPPED + 1))
    continue
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "WOULD RUN     $RID"
    continue
  fi

  echo "=== $RID  $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
  if run_py scripts/05_train.py "configs/generated/$RID.yaml" --resume \
       --num-workers "$NUM_WORKERS" \
       2>&1 | tee "runs/_logs/$RID.log"; then
    RAN=$((RAN + 1))
    # score the held-out test set while the GPU is warm; training never touched it
    if [[ "$EVAL" -eq 1 ]]; then
      run_py scripts/09_evaluate.py --run-dir "runs/$RID" --which test \
        >> "runs/_logs/$RID.log" 2>&1 \
        || echo "  (evaluation failed for $RID -- re-run 09_evaluate.py later)"
    fi
  else
    echo "FAILED        $RID (see runs/_logs/$RID.log)" | tee -a "runs/_logs/$RID.log"
    FAILED+=("$RID")
  fi
done

ELAPSED=$(( $(date +%s) - STARTED_AT ))
echo
echo "tier $TIER finished in $((ELAPSED / 60)) min: $RAN ran, $SKIPPED skipped, ${#FAILED[@]} failed"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf 'failed: %s\n' "${FAILED[@]}"
  echo "re-run this script to retry them (finished runs are skipped)."
  exit 1
fi
