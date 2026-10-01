#!/usr/bin/env python
"""Build artifacts/manifest.csv (+ class_map.json and dedup clusters).

    uv run python scripts/01_build_manifest.py [--min-images 50] [--no-dedup]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.data.manifest import build_manifest          # noqa: E402
from plantseg_xfer.paths import artifacts_dir, data_root as default_data_root  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None, help="dataset root (default: $PLANTSEG_ROOT or ./plantseg)")
    ap.add_argument("--out", default=None, help="manifest output (default: artifacts/manifest.csv)")
    ap.add_argument("--class-map", default=None, help="class map output (default: artifacts/class_map.json)")
    ap.add_argument("--min-images", type=int, default=50, help="class floor (default 50)")
    ap.add_argument("--no-dedup", action="store_true", help="skip perceptual-hash dedup")
    ap.add_argument("--dedup-policy", choices=["collapse", "none"], default="collapse",
                    help="collapse exact duplicates (default) or keep them all")
    ap.add_argument("--dedup-max-image-mad", type=float, default=1.0,
                    help="native-resolution pixel MAD confirming the same photo")
    ap.add_argument("--max-distance", type=int, default=6, help="dHash Hamming threshold")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-n", type=int, default=200, help="masks to verify (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    art = artifacts_dir()
    root = Path(args.data_root) if args.data_root else default_data_root()
    out = Path(args.out) if args.out else art / "manifest.csv"
    cmap = Path(args.class_map) if args.class_map else art / "class_map.json"

    summary = build_manifest(
        root, out, cmap,
        min_images=args.min_images,
        dedup=not args.no_dedup,
        dedup_policy=args.dedup_policy,
        dedup_max_image_mad=args.dedup_max_image_mad,
        max_distance=args.max_distance,
        workers=args.workers,
        verify_n=args.verify_n,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
