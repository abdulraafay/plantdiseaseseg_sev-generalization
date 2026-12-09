#!/usr/bin/env python
"""Snapshot the thesis sources and built documents as an immutable version.

Every time a document is created or edited, run this first (or let the build
script call it).  Nothing is ever overwritten: a snapshot directory that
already exists aborts the run.

    uv run python scripts/35_snapshot_thesis.py --label v1 --note "pre-v2 baseline"

Produces:

    docs/thesis/versions/<label>_<date>/
        sources/*.md, *.bib          the editable text
        built/*.docx                 whatever Word documents exist
        related/slides.typ, supervisor_email.md
        manifest.json                sha256 + bytes + mtime for every file
        NOTE.md                      the label, date, note and file count

The point is auditability: for any submitted number or sentence you can point
at the exact source that produced it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "thesis"
VERSIONS = SRC / "versions"

BUILT_GLOB = "LJMU_MSc_Thesis*.docx"
RELATED = [ROOT / "docs" / "slides.typ", ROOT / "docs" / "supervisor_email.md"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, help="version label, e.g. v1 or v2")
    ap.add_argument("--note", default="", help="one-line description of this state")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dest = VERSIONS / f"{args.label}_{stamp}"
    if dest.exists():
        print(f"refusing: {dest} already exists", file=sys.stderr)
        return 1
    (dest / "sources").mkdir(parents=True)
    (dest / "built").mkdir()
    (dest / "related").mkdir()

    files: list[Path] = []
    for p in sorted(SRC.glob("*.md")):
        shutil.copy2(p, dest / "sources" / p.name)
        files.append(dest / "sources" / p.name)
    for name in ("references.bib",):
        p = SRC / name
        if p.exists():
            shutil.copy2(p, dest / "sources" / name)
            files.append(dest / "sources" / name)

    candidates = sorted(SRC.glob(BUILT_GLOB))
    owned = [q for q in candidates if q.stem.endswith(f"_{args.label}")]
    if owned:                      # prefer this version's own build
        candidates = owned + [q for q in candidates if "supervisor" in q.stem]
    for p in candidates:
        shutil.copy2(p, dest / "built" / p.name)
        files.append(dest / "built" / p.name)

    for p in RELATED:
        if p.exists():
            shutil.copy2(p, dest / "related" / p.name)
            files.append(dest / "related" / p.name)

    manifest = [{
        "path": str(f.relative_to(dest)),
        "bytes": f.stat().st_size,
        "sha256": sha256(f),
        "mtime_utc": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
    } for f in files]
    (dest / "manifest.json").write_text(json.dumps({
        "label": args.label,
        "snapshot_utc": datetime.now(timezone.utc).isoformat(),
        "note": args.note,
        "files": manifest,
    }, indent=2) + "\n", encoding="utf-8")

    words = 0
    for p in (dest / "sources").glob("*.md"):
        words += len(p.read_text(encoding="utf-8").split())
    (dest / "NOTE.md").write_text(
        f"# Version {args.label} — {stamp}\n\n"
        f"{args.note or '(no note)'}\n\n"
        f"- files: {len(files)}\n"
        f"- markdown words: {words:,}\n"
        f"- manifest: `manifest.json` (sha256 per file)\n",
        encoding="utf-8")

    print(f"snapshot {args.label}: {len(files)} files, {words:,} md words -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
