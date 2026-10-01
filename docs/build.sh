#!/usr/bin/env bash
# Build the reference PDF from reference.typ using the Typst Python wheel (no system deps).
set -euo pipefail
cd "$(dirname "$0")"

uv run --with typst python - <<'PY'
import os
import typst

src_path = "reference.typ"
out_path = "PlantSeg_Reference.pdf"
with open(src_path, "rb") as f:
    source = f.read()

pdf = typst.compile(
    source,
    root=os.getcwd(),
    format="pdf",
)
with open(out_path, "wb") as f:
    f.write(pdf)
print(f"built {out_path} ({len(pdf):,} bytes)")
PY
