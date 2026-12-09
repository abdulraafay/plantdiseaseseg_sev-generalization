#!/usr/bin/env python
"""Boundary-analysis examples: input, ground-truth mask, prediction + metrics.

Picks four cases from the region-overlap results that make the conclusions
visible:

  1. complete miss      (Dice ~ 0)
  2. small-lesion fail  (small GT, low Dice -- whole lesion is "boundary")
  3. large-lesion win   (large GT, high Dice)
  4. boundary-dominated (high Dice but low boundary-F1)

    uv run --with matplotlib python scripts/27_boundary_examples.py --data-root ./plantseg --device cpu
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

spec = importlib.util.spec_from_file_location("q16", PROJECT_ROOT / "scripts" / "16_qualitative.py")
q16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q16)


def run_dir_for(fold: str) -> Path:
    rid = "E8_dlv3r50_ldo-" + fold.replace("::", "_").replace(" ", "_") + "_A2_T1_s0"
    return PROJECT_ROOT / "runs" / rid


def pick(rows):
    area = 512 * 512
    d = np.array([float(r["fg_dice"]) for r in rows])
    g = np.array([float(r["gt_px"]) for r in rows], float)
    p = np.array([float(r["pred_px"]) for r in rows], float)
    bf = np.array([float(r["boundary_f1"]) for r in rows])
    # exclude degenerate masks that fill almost the whole frame
    ok = (g < 0.9 * area) & (p < 0.9 * area)
    med = np.median(g[ok])
    used = set()

    def take(cands, key):
        cands = [j for j in cands if j not in used]
        j = key(cands)
        used.add(j)
        return j

    j0 = take([j for j in range(len(rows)) if ok[j]], lambda c: min(c, key=lambda j: d[j]))
    j1 = take([j for j in range(len(rows)) if ok[j] and g[j] < med], lambda c: min(c, key=lambda j: d[j]))
    j2 = take([j for j in range(len(rows)) if ok[j] and g[j] > med], lambda c: max(c, key=lambda j: d[j]))
    j3 = take([j for j in range(len(rows)) if ok[j] and d[j] > 0.6], lambda c: max(c, key=lambda j: d[j] - bf[j]))
    return [("Complete miss (Dice≈0)", rows[j0]),
            ("Small-lesion failure", rows[j1]),
            ("Large-lesion success", rows[j2]),
            ("Boundary-dominated (good Dice, poor edge)", rows[j3])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="artifacts/analysis/region_overlap_per_image_E8.csv")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else q16.default_data_root()
    device = q16.resolve_device(args.device)
    frame = q16.load_manifest(PROJECT_ROOT / "artifacts" / "manifest.csv")
    rows = list(csv.DictReader(open(PROJECT_ROOT / args.csv)))
    cases = pick(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"device={device}  data_root={root}")
    examples = []
    for label, r in cases:
        rd = run_dir_for(r["fold"])
        path = frame[frame["name"] == r["name"]].iloc[0]["image_path"]
        pred, gt = q16.predict_mask(rd, frame, root, path, device)
        img, gtmask = q16.load_display(root, frame, path)
        d = q16.fg_dice(pred != 0, gtmask != 0)
        print(f"  {label:44s} {r['crop']} · {r['disease']:34s} Dice {d:.2f}  BF {float(r['boundary_f1']):.2f}  "
              f"gt_px {int(float(r['gt_px']))}")
        examples.append((label, r, img, gtmask, pred, d))

    fig, axes = plt.subplots(len(examples), 3, figsize=(10.5, 3.6 * len(examples)))
    for i, (label, r, img, gt, pred, d) in enumerate(examples):
        panels = [("Input", img),
                  ("Ground truth", q16.overlay(img, gt != 0, q16.GT_COLOUR)),
                  ("Prediction", q16.overlay(img, pred != 0, q16.PRED_COLOUR))]
        for c, (t, im) in enumerate(panels):
            ax = axes[i, c]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(t, fontsize=11)
        axes[i, 0].set_ylabel(
            f"{label}\n{r['crop']} · {r['disease']}\n"
            f"Dice {d:.2f}  boundaryF1 {float(r['boundary_f1']):.2f}\n"
            f"gt {int(float(r['gt_px']))}px  sev {float(r['gt_sev']):.2f}→{float(r['pred_sev']):.2f}",
            fontsize=8, rotation=0, ha="right", va="center", labelpad=95)
    fig.suptitle("Region-overlap conclusions in pictures (disease shift, E8)", fontsize=13)
    fig.tight_layout(rect=(0.04, 0, 1, 0.98))
    outdir = PROJECT_ROOT / "docs" / "figures"
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"region_overlap_examples.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote {outdir}/region_overlap_examples.png")


if __name__ == "__main__":
    main()
