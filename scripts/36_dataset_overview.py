#!/usr/bin/env python
"""Figure 4.1 — overview of the analysis corpus.

Reads the frozen standard split and the manifest, so the figure describes
exactly the images the models see (not the raw scrape).

Outputs: docs/figures/dataset_overview.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    m = pd.read_csv(ROOT / "artifacts" / "manifest.csv").set_index("image_path")
    std = json.load(open(ROOT / "artifacts" / "splits" / "standard.json"))
    paths = std["train"] + std["val"] + std["test"]
    sub = m.loc[[p for p in paths if p in m.index]]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    ax.hist(sub["severity_gt"], bins=np.linspace(0, 1, 41), color="#2F5C99")
    ax.set_xlabel("severity proxy (diseased pixel fraction)", fontsize=9)
    ax.set_ylabel("images", fontsize=9)
    ax.set_title("(a) Severity distribution", fontsize=9)
    ax.tick_params(labelsize=8)

    ax = axes[1]
    counts = sub.groupby("plant").size().sort_values()
    ax.barh(np.arange(len(counts)), counts.values, color="#C0433B")
    ax.set_yticks(np.arange(len(counts)))
    ax.set_yticklabels(counts.index, fontsize=6)
    ax.set_xlabel("images", fontsize=9)
    ax.set_title("(b) Images per crop", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "docs" / "figures" / f"dataset_overview.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote dataset_overview.png/.pdf from {len(sub):,} images, {sub.plant.nunique()} crops")


if __name__ == "__main__":
    main()
