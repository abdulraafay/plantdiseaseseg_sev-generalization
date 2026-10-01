#!/usr/bin/env python
"""Build the standard / LOCO / leave-disease-out / oracle splits.

    uv run python scripts/03_build_splits.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.data.classmap import load_class_map          # noqa: E402
from plantseg_xfer.data.manifest import load_manifest            # noqa: E402
from plantseg_xfer.data.splits import write_splits               # noqa: E402
from plantseg_xfer.paths import artifacts_dir                    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--min-images", type=int, default=50)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    art = artifacts_dir()
    manifest = Path(args.manifest) if args.manifest else art / "manifest.csv"
    class_map = Path(args.class_map) if args.class_map else art / "class_map.json"
    out = Path(args.out_dir) if args.out_dir else art / "splits"

    df = load_manifest(manifest)
    class_ids = [c["class_id"] for c in load_class_map(class_map)["classes"]]

    summary = write_splits(df, out, class_ids,
                           min_images=args.min_images,
                           validate=not args.no_validate)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
