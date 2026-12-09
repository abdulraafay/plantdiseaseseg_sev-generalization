#!/usr/bin/env bash
# Incrementally pull run checkpoints (*.pt) from a RunPod pod into the local tree.
#
# Uses rsync (installed on the pod) so an interrupted transfer resumes mid-file
# instead of restarting from zero. Only run dirs that are *finished*
# (metrics.json present) are pulled, so a checkpoint that is still being written
# is never half-copied. Re-running is cheap: rsync skips files already complete.
#
# Usage:
#   POD_HOST=root@1.2.3.4 POD_PORT=12345 bash scripts/cloud/pull_checkpoints.sh
set -uo pipefail

POD_HOST="${POD_HOST:-root@81.27.69.179}"
POD_PORT="${POD_PORT:-43984}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/runpod_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/plantseg-xfer}"
LOCAL_DIR="${LOCAL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG="${LOCAL_DIR}/runs/_logs/pull_checkpoints.log"

mkdir -p "$(dirname "$LOG")"
log() { printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"; }

RSH="ssh -i $SSH_KEY -p $POD_PORT -o StrictHostKeyChecking=accept-new"

log "=== pull_checkpoints start  remote=$POD_HOST:$POD_PORT  local=$LOCAL_DIR ==="

# Remote: list finished run dirs (have metrics.json).
dirs_tmp="$(mktemp)"
ssh -i "$SSH_KEY" -p "$POD_PORT" "$POD_HOST" 'bash -s' > "$dirs_tmp" 2>/dev/null <<REMOTE
cd '$REMOTE_DIR'
for d in runs/*/; do
  [ -f "\${d}metrics.json" ] || continue
  echo "\${d%/}"
done
REMOTE

n_dirs=$(grep -c . "$dirs_tmp" || true)
log "finished run dirs=$n_dirs"

synced=0
failed=0
while read -r d; do
  [ -z "$d" ] && continue
  mkdir -p "$LOCAL_DIR/$d"
  # Pull checkpoints + the small result files, resumable, no deletion of
  # anything already local.
  if rsync -a --partial --inplace --timeout=300 -e "$RSH" \
       --include='*/' --include='*.pt' \
       --include='metrics.json' --include='eval_test.json' --include='status.json' \
       --exclude='*' \
       "$POD_HOST:$REMOTE_DIR/$d/" "$LOCAL_DIR/$d/" >>"$LOG" 2>&1; then
    synced=$((synced + 1))
    log "  synced  $d"
  else
    failed=$((failed + 1))
    log "  FAILED  $d"
  fi
done < "$dirs_tmp"
rm -f "$dirs_tmp"

log "=== pull_checkpoints done: synced=$synced failed=$failed ==="
