#!/usr/bin/env python
"""Qualitative mask panels for RQ1 (disease shift) and RQ3 (the mechanism).

Reuses the inference helpers from ``scripts/16_qualitative.py`` (photo + ground
truth + predicted mask). Two panels:

  qualitative_disease_panel.{png,pdf}     best / median / worst foreground Dice
                                          under *disease* shift (E8)
  qualitative_mechanism_panel.{png,pdf}   the most over-segmenting and most
                                          under-segmenting folds (RQ3 mechanism)

    uv run --with matplotlib python scripts/24_qualitative_panels.py --data-root ./plantseg --device cpu

Writes the figures and matching CSVs under artifacts/analysis/.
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

# load the existing qualitative module for its inference/overlay helpers
spec = importlib.util.spec_from_file_location("q16", PROJECT_ROOT / "scripts" / "16_qualitative.py")
q16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q16)


def label_of(fold: str) -> str:
    return fold.replace("::", " · ") if fold and "::" in fold else str(fold)


def median_err_image(fold: dict) -> int:
    errs = np.asarray(fold["errs"], float)
    return int(np.argmin(np.abs(errs - np.median(errs))))


def build_examples(exp: str, runs_dir: Path) -> list[dict]:
    folds = [q16.fold_summary(d) for d in q16.runs_for(exp, runs_dir)]
    if not folds:
        raise SystemExit(f"no complete runs for {exp}")
    folds.sort(key=lambda f: f["r2"])
    # rank by foreground Dice recorded in metrics
    import json
    def dice(f):
        return float(json.load(open(f["run_dir"] / "eval_test.json", encoding="utf-8"))["metrics"]["foreground_dice"])
    folds.sort(key=dice)
    best, worst = folds[-1], folds[0]
    med = folds[len(folds) // 2]
    out = []
    for lab, f in [("Best foreground Dice", best), ("Median foreground Dice", med),
                   ("Worst foreground Dice", worst)]:
        i = median_err_image(f)
        out.append(dict(label=lab, **q16._ex(f, i), fg_dice=dice(f)))
    return out


def build_mechanism(exp: str, runs_dir: Path) -> list[dict]:
    folds = [q16.fold_summary(d) for d in q16.runs_for(exp, runs_dir)]
    if not folds:
        raise SystemExit(f"no complete runs for {exp}")
    # most over-reporting and most under-reporting folds
    folds.sort(key=lambda f: f["mae"])
    import json
    def bias(f):
        return float(json.load(open(f["run_dir"] / "eval_test.json", encoding="utf-8"))["metrics"]["bias"])
    over = max(folds, key=bias)
    under = min(folds, key=bias)
    out = []
    for lab, f in [("Over-segmentation → over-report", over), ("Under-segmentation → under-report", under)]:
        idx = q16._indices(f, q16.NORMAL_GT) or list(range(len(f["per_image"])))
        errs = np.asarray([f["errs"][i] for i in idx], float)
        i = idx[int(np.argmax(errs))]
        out.append(dict(label=lab, **q16._ex(f, i), fg_dice=None))
    return out


def render(examples, frame, root, device, outdir, fname, title, csv_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for ex in examples:
        path = q16._path_for(frame, ex)
        pred, gt = q16.predict_mask(ex["run_dir"], frame, root, path, device)
        img, gtmask = q16.load_display(root, frame, path)
        ex["_img"], ex["_gt"], ex["_pred"] = img, gtmask, pred
        ex["fg_dice_img"] = q16.fg_dice(pred != 0, gtmask != 0)
        print(f"  {ex['label']:<34}{label_of(ex['fold']):<32}"
              f"gt {ex['gt']:.2f} pred {ex['pred']:.2f} dice {ex['fg_dice_img']:.2f}")

    fig, axes = plt.subplots(len(examples), 3, figsize=(10.5, 3.6 * len(examples)))
    if len(examples) == 1:
        axes = axes[None, :]
    for r, ex in enumerate(examples):
        panels = [("Input", ex["_img"]),
                  ("Ground truth", q16.overlay(ex["_img"], ex["_gt"] != 0, q16.GT_COLOUR)),
                  ("Prediction", q16.overlay(ex["_img"], ex["_pred"] != 0, q16.PRED_COLOUR))]
        for c, (t, im) in enumerate(panels):
            ax = axes[r, c]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(t, fontsize=11)
        axes[r, 0].set_ylabel(f"{ex['label']}\n{label_of(ex['fold'])}\n"
                              f"sev {ex['gt']:.2f}→{ex['pred']:.2f}\n"
                              f"fg Dice {ex['fg_dice_img']:.2f}",
                              fontsize=9, rotation=0, ha="right", va="center", labelpad=70)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0.05, 0, 1, 0.98))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{fname}.{ext}", dpi=170)
    plt.close(fig)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "fold", "image", "gt_sev", "pred_sev", "abs_err", "fg_dice"])
        for ex in examples:
            w.writerow([ex["label"], ex["fold"], ex["name"], f"{ex['gt']:.4f}",
                        f"{ex['pred']:.4f}", f"{ex['err']:.4f}", f"{ex['fg_dice_img']:.4f}"])
    print(f"  wrote {outdir}/{fname}.png and {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E8", help="experiment for the disease-shift panel")
    ap.add_argument("--mech-exp", default="E5", help="experiment for the mechanism panel")
    ap.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else q16.default_data_root()
    runs_dir = Path(args.runs_dir)
    device = q16.resolve_device(args.device or "cpu")
    frame = q16.load_manifest(PROJECT_ROOT / "artifacts" / "manifest.csv")
    outdir = PROJECT_ROOT / args.out
    adir = PROJECT_ROOT / "artifacts" / "analysis"

    print(f"device={device}  data_root={root}")
    print("Disease-shift panel (RQ1):")
    ex_d = build_examples(args.exp, runs_dir)
    render(ex_d, frame, root, device, outdir, "qualitative_disease_panel",
           "Disease shift (E8): best / median / worst foreground Dice on an unseen disease",
           adir / "qualitative_disease_examples.csv")

    print("Mechanism panel (RQ3):")
    ex_m = build_mechanism(args.mech_exp, runs_dir)
    render(ex_m, frame, root, device, outdir, "qualitative_mechanism_panel",
           "RQ3 mechanism: over-segmentation over-reports, under-segmentation under-reports",
           adir / "qualitative_mechanism_examples.csv")


if __name__ == "__main__":
    main()
