#!/usr/bin/env python
"""GT-vs-prediction agreement panel for the supervisor deck.

Dice is an abstraction; this shows the masks. Each row is one cross-crop case
(the same cases as ``qualitative_examples.csv``) rendered four ways:

    original | ground truth | prediction | truth vs prediction

using the inspection app's own overlay, so the colours match what the viewer
shows: ground truth is cyan, prediction is magenta, and yellow is where the two
agree. A reader can then see directly that a severe failure is the model
painting most of the leaf (magenta everywhere), not a subtle misplacement.

    uv run --with flask --with pillow --with matplotlib \
      python scripts/30_agreement_panel.py

Outputs: docs/figures/qualitative_agreement_panel.{png,pdf}
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# The app owns the overlay + inference path; reuse it so the colours and the
# prediction are identical to what the web viewer renders.
_spec = importlib.util.spec_from_file_location(
    "webapp_app", PROJECT_ROOT / "webapp" / "app.py")
app_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(app_mod)

CASES = [
    ("Good case", "Corn", "corn_rust_81.jpg",
     "Dice 0.99 · severity 0.90 → 0.90"),
    ("Moderate failure", "Grape", "grape_downy_mildew_203.jpg",
     "Dice 0.39 · severity 0.12 → 0.07"),
    ("Severe failure", "Zucchini", "zucchini_powdery_mildew_Bing_0001.jpg",
     "Dice 0.22 · severity 0.12 → 0.93"),
]
COLS = ["original", "ground truth", "prediction", "truth vs prediction"]

# The same five cases the thesis panel shows, but laid out across the page
# (cases as columns) so the figure fits a landscape slide.
WIDE = [
    ("1. works on both", "Corn", "corn_rust_81.jpg", "Dice 0.99 · sev 0.90 → 0.90"),
    ("2. moderate failure", "Grape", "grape_downy_mildew_203.jpg", "Dice 0.39 · sev 0.12 → 0.07"),
    ("3. severe failure", "Zucchini", "zucchini_powdery_mildew_Bing_0001.jpg", "Dice 0.22 · sev 0.12 → 0.93"),
    ("4. severity works", "Tomato", "tomato_bacterial_leaf_spot_google_0319.jpg", "Dice 0.99 · sev 0.60 → 0.61"),
    ("5. severity fails", "Wheat", "wheat_bacterial_leaf_streak_(black_chaff)_Bing_0019.jpg", "Dice 0.45 · sev 0.28 → 0.08"),
]
WIDE_ROWS = ["input", "ground truth", "prediction"]


def render_case(crop: str, name: str, man):
    """Original + the three mask views for one held-out-crop image."""
    run_dir = app_mod.RUNS / f"E6_cnxtb_loco-{crop}_A2_T1_s0"
    img_path = str(man.loc[name, "image_path"])
    pred_cls, gt_raw = app_mod.predict_maps(run_dir, img_path)
    orig = np.asarray(Image.open(app_mod.DATA / img_path).convert("RGB"))
    gt, pred = gt_raw != 0, pred_cls != 0
    return orig, gt, pred


def wide_panel(man) -> None:
    """Five cases as columns, input / ground truth / prediction as rows."""
    fig, axes = plt.subplots(3, len(WIDE), figsize=(15.0, 6.4))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.01,
                        wspace=0.03, hspace=0.05)
    for col, (label, crop, name, numbers) in enumerate(WIDE):
        orig, gt, pred = render_case(crop, name, man)
        panels = [orig, app_mod.overlay(orig, gt, None), app_mod.overlay(orig, None, pred)]
        for row, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(label, fontsize=13, pad=6)
        axes[2, col].set_xlabel(f"{crop}\n{numbers}", fontsize=11.5, labelpad=6)
    for row, name in enumerate(WIDE_ROWS):
        axes[row, 0].set_ylabel(name, fontsize=13, rotation=0, ha="right",
                                va="center", labelpad=52)
    fig.suptitle("The five cross-crop cases, in the stronger arm (E6) — input, ground truth, prediction",
                 fontsize=15, y=0.955)
    out = PROJECT_ROOT / "docs" / "figures" / "deck" / "qualitative_five_cases_wide"
    fig.savefig(f"{out}.png", dpi=150)
    print(f"wrote {out}.png")


def main() -> int:
    man = app_mod.frame().set_index("name")
    fig, axes = plt.subplots(len(CASES), 4, figsize=(14.6, 8.0))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.895, bottom=0.015,
                        wspace=0.02, hspace=0.06)

    for row, (label, crop, name, numbers) in enumerate(CASES):
        orig, gt, pred = render_case(crop, name, man)
        panels = [
            orig,
            app_mod.overlay(orig, gt, None),
            app_mod.overlay(orig, None, pred),
            app_mod.overlay(orig, gt, pred),
        ]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(COLS[col], fontsize=15, pad=8)
        axes[row, 0].set_ylabel(f"{label}\n{crop}\n{numbers}",
                                fontsize=12, rotation=0, ha="right",
                                va="center", labelpad=62)

    fig.suptitle("Cross-crop: where the masks agree (yellow), and where they do not",
                 fontsize=15, y=0.965)
    out = PROJECT_ROOT / "docs" / "figures" / "qualitative_agreement_panel"
    fig.savefig(f"{out}.png", dpi=150)
    fig.savefig(f"{out}.pdf")
    print(f"wrote {out}.png and {out}.pdf")

    wide_panel(man)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
