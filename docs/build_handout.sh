#!/usr/bin/env bash
# Build the one-page supervisor handout from handout.typ.
set -euo pipefail
cd "$(dirname "$0")"

uv run --with typst python - <<'PY'
import os
import typst

with open("handout.typ", "rb") as f:
    source = f.read()

pdf = typst.compile(source, root=os.getcwd(), format="pdf")
with open("Supervisor_Handout.pdf", "wb") as f:
    f.write(pdf)
print(f"built Supervisor_Handout.pdf ({len(pdf):,} bytes)")
PY
