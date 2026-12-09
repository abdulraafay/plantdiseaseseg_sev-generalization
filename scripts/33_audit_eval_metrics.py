#!/usr/bin/env python
"""Audit recorded evaluation metrics against the per-image records they came from.

Why this exists: the metrics code once had a bug that was invisible in the
aggregates -- `n_classes_present` counted every class rather than classes with
ground-truth pixels, which put the LOCO mIoU out by ~15x without changing
anything else. Aggregates can be wrong while looking plausible, so the only
check worth trusting is one that rebuilds them from a different code path.

This script recomputes the *severity* metrics from `per_image` with plain numpy,
independently of `plantseg_xfer.metrics`, and compares them with the recorded
`metrics` block. It also runs structural checks on the evaluation itself.

What it can verify   MAE, R^2, bias        (fully determined by per_image)
What it cannot       pooled foreground Dice, foreground IoU, mIoU, per-class
                     values -- these are pixel-weighted and `per_image` stores
                     only gt_sev/pred_sev, not pixel counts. They are reported
                     as UNVERIFIED rather than silently passed; verifying them
                     needs a re-inference pass.

Usage:
    python scripts/33_audit_eval_metrics.py runs/E5_*/eval_test.json
    python scripts/33_audit_eval_metrics.py --all runs/*/eval_test.json

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOL = 5e-6
UNVERIFIABLE = ("foreground_dice", "foreground_iou", "miou", "mdice", "macc", "aacc")


def recompute_severity(per_image: list[dict]) -> dict:
    """MAE / R^2 / bias straight from the per-image severities."""
    gt = np.asarray([r["gt_sev"] for r in per_image], dtype=float)
    pred = np.asarray([r["pred_sev"] for r in per_image], dtype=float)
    resid = pred - gt
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(resid))),
        "bias": float(np.mean(resid)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "n": int(gt.size),
        "_ss_tot": ss_tot,
    }


def audit(path: Path) -> tuple[list[str], list[str], dict]:
    """Return (failures, warnings, summary) for one eval_test.json."""
    fails: list[str] = []
    warns: list[str] = []
    rec = json.loads(path.read_text(encoding="utf-8"))
    metrics = rec.get("metrics", {})
    per_image = rec.get("per_image", [])
    split = rec.get("split", {})

    # --- structural -------------------------------------------------------
    n_metrics = metrics.get("n_images")
    if n_metrics != len(per_image):
        fails.append(f"n_images={n_metrics} but len(per_image)={len(per_image)}")
    if not per_image:
        fails.append("per_image is empty")
        return fails, warns, {}

    gt = np.asarray([r["gt_sev"] for r in per_image], dtype=float)
    pred = np.asarray([r["pred_sev"] for r in per_image], dtype=float)
    if not np.all(np.isfinite(gt)):
        fails.append("non-finite gt_sev")
    if not np.all(np.isfinite(pred)):
        fails.append("non-finite pred_sev")
    if np.any((gt < -1e-9) | (gt > 1 + 1e-9)):
        fails.append(f"gt_sev outside [0,1]: min={gt.min():.4f} max={gt.max():.4f}")
    if np.any((pred < -1e-9) | (pred > 1 + 1e-9)):
        fails.append(f"pred_sev outside [0,1]: min={pred.min():.4f} max={pred.max():.4f}")

    # --- the held-out crop must actually be held out ----------------------
    fold = split.get("fold")
    if split.get("name") == "loco" and fold:
        plants = {r.get("plant") for r in per_image}
        if plants != {fold}:
            fails.append(f"LOCO fold {fold!r} but per_image contains plants {sorted(plants)}")

    # --- metric recomputation --------------------------------------------
    mine = recompute_severity(per_image)
    if not np.isfinite(mine["r2"]):
        warns.append("R^2 undefined (zero variance in gt_sev)")
    for key in ("mae", "r2", "bias"):
        recorded = metrics.get(key)
        if recorded is None:
            fails.append(f"{key} missing from metrics")
        elif np.isfinite(mine[key]) and abs(recorded - mine[key]) > TOL:
            fails.append(f"{key}: recorded {recorded:.6f} vs recomputed {mine[key]:.6f} "
                         f"(delta {recorded - mine[key]:+.2e})")

    return fails, warns, {"n": mine["n"], "mae": mine["mae"], "r2": mine["r2"],
                          "bias": mine["bias"], "fold": fold}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="eval_test.json files")
    ap.add_argument("--quiet", action="store_true", help="only print failures")
    args = ap.parse_args()

    n_fail = n_warn = 0
    if not args.quiet:
        print(f"{'run':44s}  {'n':>5s}  {'mae':>7s}  {'r2':>8s}  {'bias':>8s}  verdict")
        print("-" * 92)

    for path in args.paths:
        if not path.exists():
            print(f"{path}: MISSING")
            n_fail += 1
            continue
        fails, warns, s = audit(path)
        n_fail += len(fails)
        n_warn += len(warns)
        if not args.quiet:
            if s:
                print(f"{path.parent.name[:44]:44s}  {s['n']:5d}  {s['mae']:7.4f}  "
                      f"{s['r2']:+8.4f}  {s['bias']:+8.4f}  "
                      f"{'FAIL' if fails else 'ok'}")
        for f in fails:
            print(f"  FAIL {path.parent.name}: {f}")
        for w in warns:
            print(f"  warn {path.parent.name}: {w}")

    if not args.quiet:
        print("-" * 92)
        print(f"severity metrics verified on {len(args.paths)} run(s); "
              f"{n_fail} failure(s), {n_warn} warning(s)")
        print(f"NOT verified from stored artifacts: {', '.join(UNVERIFIABLE)}")
        print("  (pixel-weighted; needs a re-inference pass, not a JSON check)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
