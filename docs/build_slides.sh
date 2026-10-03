#!/usr/bin/env bash
# Build the supervisor slide deck from slides.typ using the Typst Python wheel.
set -euo pipefail
cd "$(dirname "$0")"

uv run --with typst python - <<'PY'
import os
import typst

with open("slides.typ", "rb") as f:
    source = f.read()

pdf = typst.compile(source, root=os.getcwd(), format="pdf")
with open("Supervisor_Update.pdf", "wb") as f:
    f.write(pdf)
print(f"built Supervisor_Update.pdf ({len(pdf):,} bytes)")
PY
