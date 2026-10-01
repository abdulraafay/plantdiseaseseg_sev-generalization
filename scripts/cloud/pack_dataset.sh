#!/usr/bin/env bash
# Pack the read-only dataset for upload to a pod's persistent volume.
#
#   bash scripts/cloud/pack_dataset.sh                  # -> plantseg_dataset.tar
#   bash scripts/cloud/pack_dataset.sh /tmp/ds.tar --gzip
#
# Images are already JPEG, so gzip mostly wastes CPU; plain tar is the default.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${PLANTSEG_ROOT:-$REPO_ROOT/plantseg}"

OUT=""
GZIP=0
for arg in "$@"; do
  case "$arg" in
    --gzip) GZIP=1 ;;
    *) OUT="$arg" ;;
  esac
done
[[ -n "$OUT" ]] || OUT="$REPO_ROOT/plantseg_dataset.tar"
[[ "$GZIP" -eq 1 ]] && [[ "$OUT" != *.gz ]] && OUT="$OUT.gz"

if [[ ! -d "$ROOT/images" ]]; then
  echo "FAIL: no dataset at $ROOT (set PLANTSEG_ROOT)" >&2
  exit 1
fi

PARENT="$(dirname "$ROOT")"
NAME="$(basename "$ROOT")"
echo "packing $ROOT -> $OUT"

# COPYFILE_DISABLE stops macOS tar emitting an AppleDouble "._" sidecar for every
# file that carries extended attributes. On a 7,774-image dataset that is 15,562
# junk files which pollute the pod, inflate the file count, and make the extract
# report thousands of spurious errors. Excluding them is belt-and-braces.
TAR_EXCLUDES=(--exclude='._*' --exclude='.DS_Store')
if [[ "$GZIP" -eq 1 ]]; then
  COPYFILE_DISABLE=1 tar -czf "$OUT" "${TAR_EXCLUDES[@]}" -C "$PARENT" "$NAME"
else
  COPYFILE_DISABLE=1 tar -cf "$OUT" "${TAR_EXCLUDES[@]}" -C "$PARENT" "$NAME"
fi

if command -v sha256sum >/dev/null 2>&1; then
  SHA="$(sha256sum "$OUT" | awk '{print $1}')"
else
  SHA="$(shasum -a 256 "$OUT" | awk '{print $1}')"
fi

echo "created $(du -h "$OUT" | cut -f1)  $OUT"
echo "sha256   $SHA"
cat <<EOF

Upload it to the pod's persistent volume, then unpack on the pod.

Verify the transfer first -- a truncated upload is the classic silent failure:

  # on the pod
  sha256sum /workspace/$(basename "$OUT")     # must print $SHA
  tar -xf /workspace/$(basename "$OUT") -C /workspace
  export PLANTSEG_ROOT=/workspace/$NAME

Ways to get it there:

  # option A -- runpodctl (peer-to-peer; both machines must be online at once)
  runpodctl send "$OUT"          # on this machine; prints a one-time code
  runpodctl receive <code>       # on the pod, in /workspace

  # option B -- scp over a direct TCP port (Runpod: expose 22/tcp on the pod).
  # The ssh.runpod.io proxy does NOT support scp/sftp/rsync -- only a shell.
  scp -P <port> -i ~/.ssh/<key> "$OUT" root@<host>:/workspace/

  # option C -- rclone to cloud storage (Drive / S3 / Backblaze)
  rclone copy "$OUT" remote:plantseg-xfer/
EOF
