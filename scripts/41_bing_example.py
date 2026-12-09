#!/usr/bin/env python
"""Render the single Zucchini image discussed as a second failure example.

The thesis text names ``zucchini_powdery_mildew_Bing_0298.jpg`` as a case where
the mask is close but the severity scalar is not. This script renders that one
image (input, ground truth, prediction) so the named image is visible in the
thesis rather than only described.

    uv run python scripts/41_bing_example.py --exp E6

Output: docs/figures/qualitative_bing_0298.{png,pdf}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "q16", PROJECT_ROOT / "scripts" / "16_qualitative.py")
q16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(q16)

from plantseg_xfer.data.manifest import load_manifest          # noqa: E402
from plantseg_xfer.paths import data_root as default_data_root  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E6")
    ap.add_argument("--crop", default="Zucchini")
    ap.add_argument("--name", default="zucchini_powdery_mildew_Bing_0298.jpg")
    ap.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(args.data_root) if args.data_root else default_data_root()
    run_dir = Path(args.runs_dir) / f"{args.exp}_cnxtb_loco-{args.crop}_A2_T1_s0"
    ev = json.load(open(run_dir / "eval_test.json", encoding="utf-8"))
    row = next(p for p in ev["per_image"] if p["name"] == args.name)

    frame = load_manifest(PROJECT_ROOT / "artifacts" / "manifest.csv")
    path = frame[frame["name"] == args.name].iloc[0]["image_path"]
    pred, gt = q16.predict_mask(run_dir, frame, root, path, q16.resolve_device(args.device or "auto"))
    img, gtmask = q16.load_display(root, frame, path)
    dice = q16.fg_dice(pred != 0, gtmask != 0)

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.35))
    panels = [("Input", img),
              ("Ground truth", q16.overlay(img, gtmask != 0, q16.GT_COLOUR)),
              ("Prediction", q16.overlay(img, pred != 0, q16.PRED_COLOUR))]
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel(
        f"High-severity failure\n{args.crop}\nsev {row['gt_sev']:.2f}→{row['pred_sev']:.2f}\n"
        f"fg Dice {dice:.2f}\ncrop R² {ev['metrics']['r2']:+.2f}",
        fontsize=10.5, rotation=0, ha="right", va="center", labelpad=62)
    fig.suptitle("A second Zucchini case: the mask is close, the severity is not",
                 fontsize=13)
    fig.tight_layout(rect=(0.07, 0, 1, 0.98))
    outdir = PROJECT_ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"qualitative_bing_0298.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote {outdir}/qualitative_bing_0298.png  dice={dice:.3f}  "
          f"sev {row['gt_sev']:.3f}->{row['pred_sev']:.3f}")


if __name__ == "__main__":
    main()
