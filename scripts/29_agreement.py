#!/usr/bin/env python
"""Agreement analysis for the severity proxy (Lin's concordance correlation).

Severity is an image-relative disease-pixel-proportion proxy. The phytopathology
literature reports *agreement* between an estimate and the actual value using
Lin's concordance correlation coefficient (Lin, 1989), which factorises into

    CCC = precision (Pearson r) x bias coefficient
    bias coefficient C_b = 2 / (v + 1/v + u^2)
    scale shift    v = SD(actual) / SD(estimate)      (1 = perfect)
    location shift u = (mean(actual) - mean(estimate)) / sqrt(SD_a * SD_e)  (0 = perfect)

This complements R2: R2 = 1 - SSE/SST is a *variance-explained* ratio and is
sensitive to how tightly the severities are spread (see Chiang et al. 2021 on
the range-dependence of severity-accuracy indices). CCC instead separates the
three ways an estimate can disagree: shape (r), scale (v) and offset (u).

Reference points: in plant pathology CCC >= ~0.90 is taken as "accurate".

Deliverables
------------
artifacts/analysis/agreement_ccc.csv     CCC + components per condition
docs/figures/agreement_ccc.{png,pdf}     actual-vs-estimated scatter per condition

    uv run --with matplotlib python scripts/29_agreement.py
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_LDO = {
    # Single-disease crops: holding out their only disease also removes the crop
    # from training, so the fold is a crop-and-disease holdout, not clean
    # disease shift. All nine are excluded.
    "Bean::bean rust",
    "Bell pepper::bell pepper blossom end rot",
    "Cabbage::cabbage black rot",
    "Cherry::cherry leaf spot",
    "Ginger::ginger sheath blight",
    "Lettuce::lettuce downy mildew",
    "Maple::maple tar spot",
    "Rice::rice blast",
    "Squash::squash powdery mildew",
}

# (label, experiments, folds to exclude)
CONDITIONS = [
    ("in-domain (DeepLabV3+/R50)", ["E2"], None),
    ("crop shift (E5, DeepLabV3+/R50)", ["E5"], None),
    ("crop shift (E6, ConvNeXt-B)", ["E6"], None),
    ("disease shift (E8, 49 clean)", ["E8"], EXCLUDE_LDO),
]


# ---------------------------------------------------------------- statistics
def ccc(actual: np.ndarray, est: np.ndarray) -> dict:
    """Lin's CCC and its components (actual vs estimate)."""
    sx, sy = float(actual.std()), float(est.std())
    mx, my = float(actual.mean()), float(est.mean())
    if sx == 0 or sy == 0:
        return dict(ccc=float("nan"), precision=float("nan"), bias_coef=float("nan"),
                    scale_shift=float("nan"), location_shift=float("nan"))
    r = float(np.corrcoef(actual, est)[0, 1])
    v = sx / sy                        # scale shift   (1 = perfect)
    u = (mx - my) / np.sqrt(sx * sy)   # location shift (0 = perfect)
    cb = 2.0 / (v + 1.0 / v + u * u)   # bias coefficient (1 = perfect)
    return dict(ccc=r * cb, precision=r, bias_coef=cb, scale_shift=v, location_shift=u)


def boot_ccc(folds, n=5000, seed=0):
    """Bootstrap CI for CCC.

    Resamples the unit that varies: folds when there is more than one, otherwise
    the images within the single test set.
    """
    rng = np.random.default_rng(seed)
    out = []
    if len(folds) > 1:
        for _ in range(n):
            pick = rng.integers(0, len(folds), size=len(folds))
            gt = np.concatenate([folds[i][0] for i in pick])
            pr = np.concatenate([folds[i][1] for i in pick])
            out.append(ccc(gt, pr)["ccc"])
    else:
        gt, pr = folds[0]
        k = len(gt)
        for _ in range(n):
            p = rng.integers(0, k, size=k)
            out.append(ccc(gt[p], pr[p])["ccc"])
    out = np.asarray([x for x in out if np.isfinite(x)], float)
    if out.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def load_condition(exps, exclude=None):
    """Per-fold (actual, estimate) arrays for one condition."""
    folds = []
    for exp in exps:
        for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
            d = json.load(open(path, encoding="utf-8"))
            if not d.get("per_image"):
                continue
            fold = d["split"].get("fold")
            if exclude and fold in exclude:
                continue
            gt = np.array([p["gt_sev"] for p in d["per_image"]], float)
            pr = np.array([p["pred_sev"] for p in d["per_image"]], float)
            folds.append((gt, pr))
    return folds


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def main():
    out = PROJECT_ROOT / "artifacts" / "analysis"
    rows = []
    for label, exps, exclude in CONDITIONS:
        folds = load_condition(exps, exclude)
        gt = np.concatenate([f[0] for f in folds])
        pr = np.concatenate([f[1] for f in folds])
        m = ccc(gt, pr)
        lo, hi = boot_ccc(folds)
        ci_unit = "folds" if len(folds) > 1 else "images"
        rows.append(dict(condition=label, n_images=len(gt), n_folds=len(folds), ci_unit=ci_unit,
                         ccc=m["ccc"], ccc_lo=lo, ccc_hi=hi,
                         precision=m["precision"], bias_coef=m["bias_coef"],
                         scale_shift=m["scale_shift"], location_shift=m["location_shift"]))
        print(f"{label:34s} n={len(gt):5d} folds={len(folds):2d} | "
              f"CCC {m['ccc']:.3f} [{lo:.3f},{hi:.3f}] ({ci_unit}) | "
              f"precision {m['precision']:.3f} | scale {m['scale_shift']:.2f} | "
              f"loc {m['location_shift']:+.2f} | Cb {m['bias_coef']:.3f}")

    write_csv(out / "agreement_ccc.csv", rows,
              ["condition", "n_images", "n_folds", "ci_unit", "ccc", "ccc_lo", "ccc_hi",
               "precision", "bias_coef", "scale_shift", "location_shift"])
    print(f"\nwrote {(out / 'agreement_ccc.csv').relative_to(PROJECT_ROOT)}")

    # ---- figure: actual vs estimated per condition -------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 9.0))
    for ax, r, (label, exps, exclude) in zip(axes.ravel(), rows, CONDITIONS):
        folds = load_condition(exps, exclude)
        gt = np.concatenate([f[0] for f in folds])
        pr = np.concatenate([f[1] for f in folds])
        ax.scatter(gt, pr, s=5, alpha=0.16, color="#2F5C99", edgecolor="none")
        ax.plot([0, 1], [0, 1], color="#C0433B", lw=1.3, label="perfect agreement")
        lim = max(gt.max(), pr.max()) * 1.03
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("actual severity proxy"); ax.set_ylabel("estimated severity proxy")
        ax.set_title(label, fontsize=10)
        txt = (f"CCC {r['ccc']:.2f} [{r['ccc_lo']:.2f}, {r['ccc_hi']:.2f}]\n"
               f"precision r {r['precision']:.2f}\n"
               f"scale shift {r['scale_shift']:.2f}   location {r['location_shift']:+.2f}\n"
               f"bias coefficient {r['bias_coef']:.3f}")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(fc="white", ec="0.7", alpha=0.9, boxstyle="round,pad=0.4"))
        ax.grid(alpha=0.25)
    fig.suptitle("Severity agreement — Lin's CCC (dashed red = perfect agreement)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figdir = PROJECT_ROOT / "docs" / "figures"
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"agreement_ccc.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote {(figdir / 'agreement_ccc.png').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
