#!/usr/bin/env python
"""Build the like-for-like shift-ladder chart used in the defence deck.

Values are the paired rows of Table 5.9 in the thesis:
  in-domain (paired, 14 crops), crop shift (E5, 14 crops),
  disease shift (E8, 49 clean folds).
The thesis figure (Figure 5.10) plots the pooled in-domain comparator;
the deck uses the paired comparator so the chart agrees with the headline
cards on slide 9.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "presentation" / "assets" / "shift_ladder_paired.png"

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.edgecolor"] = "#B8C4D6"
plt.rcParams["axes.linewidth"] = 0.8

BLUE = "#2F5C99"
RED = "#B3261E"
GRAY = "#4D4D4D"

labels = ["in-domain\n(paired)", "crop\nshift", "disease\nshift"]
x = np.arange(len(labels))

dice = np.array([0.755, 0.656, 0.636])
dice_lo = np.array([0.728, 0.627, 0.593])
dice_hi = np.array([0.783, 0.686, 0.674])

r2 = np.array([0.484, 0.163, -0.012])
r2_lo = np.array([0.306, 0.003, -0.277])
r2_hi = np.array([0.654, 0.318, 0.193])

fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=200)

# Localisation
ax = axes[0]
ax.errorbar(x, dice, yerr=[dice - dice_lo, dice_hi - dice],
            fmt="o-", color=BLUE, ecolor=BLUE, capsize=6,
            lw=2.5, ms=10, mfc=BLUE, mec="white", mew=1.2)
for xi, yi, hi in zip(x, dice, dice_hi):
    ax.annotate(f"{yi:.3f}", (xi, hi + 0.012), ha="center", va="bottom",
                fontsize=14, color=BLUE, fontweight="bold")
ax.set_title("Localisation", fontsize=18, color=GRAY, pad=10)
ax.set_ylabel("foreground Dice", fontsize=15, color=GRAY)
ax.set_ylim(0.57, 0.82)
ax.axhline(0.755, color=BLUE, lw=0.8, ls=":", alpha=0.5)

# Severity
ax = axes[1]
ax.errorbar(x, r2, yerr=[r2 - r2_lo, r2_hi - r2],
            fmt="o-", color=RED, ecolor=RED, capsize=6,
            lw=2.5, ms=10, mfc=RED, mec="white", mew=1.2)
for xi, yi, hi, lo in zip(x, r2, r2_hi, r2_lo):
    if yi >= 0:
        ax.annotate(f"{yi:+.3f}", (xi, hi + 0.025), ha="center", va="bottom",
                    fontsize=14, color=RED, fontweight="bold")
    else:
        ax.annotate(f"{yi:+.3f}", (xi, lo - 0.025), ha="center", va="top",
                    fontsize=14, color=RED, fontweight="bold")
ax.axhline(0, color=GRAY, lw=1.0)
ax.set_title("Severity (R² < 0 = worse than baseline)", fontsize=16, color=GRAY, pad=10)
ax.set_ylabel("severity R²", fontsize=15, color=GRAY)
ax.set_ylim(-0.35, 0.72)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14, color=GRAY)
    ax.tick_params(axis="y", labelsize=13, colors=GRAY)
    ax.grid(axis="y", color="#E3E8EF", lw=0.9)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

fig.suptitle("Like-for-like shift ladder", fontsize=21, fontweight="bold",
             color="#1F3864", y=0.98)
fig.text(0.5, 0.905,
         "14 crops scored both ways  ·  disease shift uses 49 clean disease folds  ·  bars are 95% bootstrap intervals",
         ha="center", fontsize=12, color=GRAY)

fig.tight_layout(rect=[0, 0, 1, 0.88])
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
print(f"wrote {OUT}")
