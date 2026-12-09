#!/usr/bin/env python
"""Severity-proxy distribution shape, per disease.

Characterises the *label* (image-relative disease-pixel proportion) so we know
what kind of target the model is being asked to regress: is it concentrated near
zero, broad, skewed, or multi-modal?

Deliverables (artifacts/analysis/):
  severity_distributions.csv        per-disease shape statistics
figures (docs/figures/):
  severity_violin_by_disease.{png,pdf}   per-disease spread, sorted by median
  severity_hist_grid.{png,pdf}           per-disease histograms (shape at a glance)
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "artifacts" / "manifest.csv"


def kde_peaks(x: np.ndarray, n_grid: int = 256, prominence: float = 0.15) -> int:
    """Number of prominent modes via a Gaussian KDE (Silverman bandwidth)."""
    x = np.asarray(x, float)
    if x.size < 8 or np.ptp(x) == 0:
        return 1
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    scale = min(sd, iqr / 1.34) if iqr > 0 else sd
    bw = max(0.9 * scale * x.size ** (-1 / 5), 1e-3)
    grid = np.linspace(x.min(), x.max(), n_grid)
    d = (grid[:, None] - x[None, :]) / bw
    dens = np.exp(-0.5 * d ** 2).mean(axis=1) / (bw * np.sqrt(2 * np.pi))
    peaks = np.where((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]))[0] + 1
    if peaks.size == 0:
        return 1
    keep = [p for p in peaks if dens[p] >= prominence * dens.max()]
    return max(1, len(keep))


def classify(skew: float, frac_low: float, modes: int, iqr: float) -> str:
    if frac_low > 0.5:
        return "zero-dominated"
    if frac_low > 0.25 and modes >= 2:
        return "zero-inflated, right-skewed"
    if modes >= 2:
        return "bimodal"
    if skew > 1.2:
        return "right-skewed"
    return "broad / near-symmetric"


def main():
    rows = list(csv.DictReader(open(MANIFEST)))
    by_dis = defaultdict(list)
    for r in rows:
        by_dis[f"{r['plant']}::{r['disease']}"].append(float(r["severity_gt"]))

    out = []
    for d, v in sorted(by_dis.items()):
        v = np.asarray(v, float)
        sd = v.std(ddof=1) if v.size > 1 else 0.0
        skew = float(((v - v.mean()) ** 3).mean() / (sd ** 3 + 1e-12)) if sd > 0 else 0.0
        kurt = float(((v - v.mean()) ** 4).mean() / (sd ** 4 + 1e-12) - 3) if sd > 0 else 0.0
        q25, q75 = np.percentile(v, [25, 75])
        modes = kde_peaks(v)
        frac_low = float((v < 0.05).mean())
        out.append(dict(crop=d.split("::")[0], disease=d.split("::")[1], n=len(v),
                        mean=float(v.mean()), median=float(np.median(v)), sd=float(sd),
                        q25=float(q25), q75=float(q75), iqr=float(q75 - q25),
                        skew=skew, kurtosis=kurt, modes=modes,
                        frac_lt_0p05=frac_low, frac_gt_0p5=float((v > 0.5).mean()),
                        shape=classify(skew, frac_low, modes, float(q75 - q25))))

    csv_path = PROJECT_ROOT / "artifacts" / "analysis" / "severity_distributions.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        for r in out:
            w.writerow({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})

    shapes = defaultdict(int)
    for r in out:
        shapes[r["shape"]] += 1
    allv = np.concatenate([np.asarray(v) for v in by_dis.values()])
    print(f"diseases: {len(out)}   images: {len(allv)}")
    print(f"pooled severity: mean={allv.mean():.3f} median={np.median(allv):.3f} "
          f"sd={allv.std():.3f} frac<0.05={np.mean(allv<0.05):.2f} frac>0.5={np.mean(allv>0.5):.2f}")
    print("shape counts:", dict(shapes))
    print(f"{'disease':<44}{'n':>5}{'med':>7}{'IQR':>7}{'skew':>7}{'kurt':>7}{'modes':>6}{'<0.05':>7}  shape")
    for r in sorted(out, key=lambda r: r["median"]):
        print(f"{r['crop']+' · '+r['disease']:<44}{r['n']:>5}{r['median']:>7.2f}{r['iqr']:>7.2f}"
              f"{r['skew']:>7.2f}{r['kurtosis']:>7.1f}{r['modes']:>6}{r['frac_lt_0p05']:>7.2f}  {r['shape']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    figdir = PROJECT_ROOT / "docs" / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    order = sorted(out, key=lambda r: r["median"])
    data = [np.asarray(by_dis[f"{r['crop']}::{r['disease']}"]) for r in order]
    labels = [f"{r['crop']} · {r['disease']}" for r in order]

    # violin
    fig, ax = plt.subplots(figsize=(7.6, 12))
    parts = ax.violinplot(data, positions=np.arange(len(data)), vert=False,
                          showmedians=True, widths=0.9)
    for pc in parts["bodies"]:
        pc.set_facecolor("#2F5C99"); pc.set_alpha(0.6)
    ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("severity proxy (disease-pixel proportion)")
    ax.set_title("Severity-proxy distribution per disease (sorted by median)")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"severity_violin_by_disease.{ext}", dpi=150)
    plt.close(fig)

    # histogram grid
    ncol = 6
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 1.5 * nrow), sharex=True)
    for ax, r, v in zip(axes.ravel(), order, data):
        ax.hist(v, bins=12, range=(0, 1), color="#2F5C99", alpha=0.85)
        ax.set_title(f"{r['crop']}·{r['disease']}", fontsize=5.5)
        ax.tick_params(labelsize=5)
        ax.text(0.98, 0.9, f"n={r['n']}", transform=ax.transAxes, ha="right", fontsize=5)
    for ax in axes.ravel()[len(order):]:
        ax.axis("off")
    fig.suptitle("Severity-proxy histograms per disease", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"severity_hist_grid.{ext}", dpi=160)
    plt.close(fig)
    print(f"wrote figures to {figdir}")


if __name__ == "__main__":
    main()
