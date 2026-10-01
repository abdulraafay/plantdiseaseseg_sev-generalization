#!/usr/bin/env python
"""Freeze the study: hash the manifest, class map and every split.

    uv run python scripts/04_preregister.py            # write the record
    uv run python scripts/04_preregister.py --verify   # check nothing changed

Writes artifacts/preregistration.json -- the pre-registration record.
``--verify`` is what a cloud pod runs before training, to prove the frozen
inputs it is about to use are byte-identical to the ones that were registered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.paths import artifacts_dir  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_files(art: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for rel in ("manifest.csv", "class_map.json"):
        p = art / rel
        if p.exists():
            files[rel] = sha256(p)
    for p in sorted((art / "splits").rglob("*.json")):
        files[str(p.relative_to(art))] = sha256(p)
    return files


def verify(art: Path, record: Path) -> int:
    if not record.exists():
        print(f"FAIL: no pre-registration record at {record}", file=sys.stderr)
        return 1
    doc = json.loads(record.read_text(encoding="utf-8"))
    expected: dict[str, str] = doc.get("sha256", {})
    actual = compute_files(art)

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k])

    for label, items in (("missing", missing), ("changed", changed), ("extra", extra)):
        for k in items:
            print(f"{label}: {k}")
    if missing or changed:
        print(f"FAIL: {len(changed)} changed, {len(missing)} missing "
              f"(frozen {doc.get('frozen_at')})", file=sys.stderr)
        return 1
    print(f"OK: {len(actual)} frozen files verified "
          f"({len(extra)} extra not in the record)" if extra else
          f"OK: all {len(actual)} frozen files verified")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    art = Path(args.artifacts) if args.artifacts else artifacts_dir()
    out = Path(args.out) if args.out else art / "preregistration.json"

    if args.verify:
        raise SystemExit(verify(art, out))

    files = compute_files(art)
    doc = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "criteria": {
            "class_floor_min_images": 50,
            "loco_min_diseases_per_crop": 2,
            "duplicate_candidate": "identical 64-bit dHash (Hamming distance 0)",
            "duplicate_confirmation": "native-resolution grayscale pixel MAD <= 1.0 (order-independent diameter test)",
            "duplicate_policy": "single-label and same-crop multi-label -> keep 1 representative; cross-crop multi-label -> drop all",
            "model_selection": "training-domain validation only (never the held-out domain)",
            "metrics": "binary-foreground Dice/IoU + severity MAE/R2; closed-set mIoU on the standard split only",
            "bootstrap_n": 1000,
        },
        "n_files": len(files),
        "sha256": files,
    }
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "n_files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
