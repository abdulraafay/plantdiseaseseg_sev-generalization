#!/usr/bin/env bash
# SHA-256 verify every local run checkpoint against the pod.
#
# For every *.pt in a finished run dir on the pod, confirm a byte-identical copy
# exists locally. Reports MISSING (not local) and MISMATCH (different hash).
# The remote hashing is niced so it does not disturb a live training run.
#
# Usage:
#   POD_HOST=root@1.2.3.4 POD_PORT=12345 bash scripts/cloud/verify_checkpoints.sh
set -uo pipefail

POD_HOST="${POD_HOST:-root@81.27.69.179}"
POD_PORT="${POD_PORT:-43984}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/runpod_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/plantseg-xfer}"
LOCAL_DIR="${LOCAL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

echo "=== hashing remote *.pt in finished dirs (nice -n 19) ==="
ssh -i "$SSH_KEY" -p "$POD_PORT" "$POD_HOST" 'bash -s' <<REMOTE
cd '$REMOTE_DIR'
for d in runs/*/; do
  [ -f "\${d}metrics.json" ] || continue
  find "\$d" -maxdepth 1 -name '*.pt' -print0 | xargs -0 -r nice -n 19 sha256sum
done > /tmp/remote_sha.txt
echo "remote files hashed: \$(wc -l < /tmp/remote_sha.txt)"
REMOTE

echo "=== fetching remote digest list ==="
scp -i "$SSH_KEY" -P "$POD_PORT" "$POD_HOST:/tmp/remote_sha.txt" /tmp/remote_sha.txt >/dev/null

echo "=== hashing local *.pt ==="
cd "$LOCAL_DIR"
find runs -maxdepth 2 -name '*.pt' -print0 | xargs -0 -r shasum -a 256 > /tmp/local_sha.txt
echo "local files hashed: $(wc -l < /tmp/local_sha.txt)"

echo "=== comparing ==="
python3 - <<'PY'
def load(p):
    d = {}
    for line in open(p):
        parts = line.rstrip("\n").split(None, 1)
        if len(parts) == 2:
            h, f = parts
            d[f.lstrip("*")] = h
    return d

loc = load("/tmp/local_sha.txt")
rem = load("/tmp/remote_sha.txt")
missing = [f for f in rem if f not in loc]
mismatch = [f for f in rem if f in loc and loc[f] != rem[f]]

print(f"remote files : {len(rem)}")
print(f"local files  : {len(loc)}")
print(f"MISSING local: {len(missing)}")
print(f"HASH MISMATCH: {len(mismatch)}")
for f in missing[:50]:
    print("  MISSING ", f)
for f in mismatch[:50]:
    print("  MISMATCH", f)
print("VERDICT:", "ALL VERIFIED" if not missing and not mismatch else "INCOMPLETE")
PY
