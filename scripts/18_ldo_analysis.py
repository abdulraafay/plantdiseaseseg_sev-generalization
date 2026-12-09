#!/usr/bin/env python
"""Leave-disease-out (LDO) analysis of the E8 sweep -- reviewer-facing tables + figures.

E8 holds out *one disease* at a time (58 folds), keeping its crop in training.
This is the disease-shift counterpart to the crop-shift LOCO runs (E5/E6): it
lets us ask whether the model's failure is specific to *unseen crops* or also
appears for *unseen diseases on a seen crop*.

Everything is read from the ``eval_test.json`` files each E8 run already wrote
(``per_image`` carries ``gt_sev`` / ``pred_sev``), so this needs no GPU, no pod
and no dataset. It runs on the laptop.

Severity is an image-relative disease-pixel-proportion *proxy*: the fraction of
an image's pixels that are diseased. All MAE/R2 numbers refer to that proxy.

Notes:
  * The held-out disease has no training images, so per-class IoU for it is 0 by
    construction -- we therefore lead with *foreground* Dice (disease vs
    background), not mIoU.
  * Each fold is one disease, so per-fold R2 measures *within-disease* severity
    ranking; the aggregate averages each disease equally (the "unbiased average"
    that makes E8 comparable to the crop-shift LOCO mean).

Outputs (under ``artifacts/analysis/``):
  ldo_per_disease.csv   one row per held-out disease
  ldo_per_crop.csv      one row per crop (mean over its diseases)
  ldo_report.md         tables ready to paste into the dissertation
and figures under ``docs/figures/``:
  ldo_dice_by_disease.{png,pdf}
  ldo_r2_by_disease.{png,pdf}
  ldo_vs_cropshift.{png,pdf}
  ldo_severity_scatter.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# In-domain / crop-shift reference numbers are read live from their eval files
# when present, so the comparison figure never hard-codes stale values.
REF_EXPS = {
    "E2": "in-domain (DeepLabV3+/R50)",
    "E5": "crop-shift (DeepLabV3+/R50, 14)",
    "E6": "crop-shift (ConvNeXt-B, 9)",
}


def _r2(gt: np.ndarray, pr: np.ndarray) -> float:
    ss_res = float(np.sum((gt - pr) ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _boot_ci(vals: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over folds (each fold = one disease)."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n, vals.size))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def iter_ldo_evals():
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / "E8_dlv3r50_ldo-*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("split", {}).get("name") == "leave_disease_out" and d.get("per_image"):
            yield d["run_id"], d


def load_folds() -> list[dict]:
    rows: list[dict] = []
    for run_id, d in iter_ldo_evals():
        fold = d["split"].get("fold", "")
        crop, _, disease = fold.partition("::")
        gt = np.array([x["gt_sev"] for x in d["per_image"]], dtype=float)
        pr = np.array([x["pred_sev"] for x in d["per_image"]], dtype=float)
        m = d["metrics"]
        base = float(gt.mean())
        rows.append(dict(
            run_id=run_id, crop=crop, disease=disease, fold=fold, n=len(gt),
            fg_dice=float(m["foreground_dice"]),
            fg_iou=float(m["foreground_iou"]),
            fg_prec=float(m["foreground_precision"]),
            fg_rec=float(m["foreground_recall"]),
            mae=float(m["mae"]), r2=float(m["r2"]), bias=float(m["bias"]),
            mean_gt=base, mean_pred=float(pr.mean()),
            base_mae=float(np.mean(np.abs(gt - base))),
            worse_than_baseline=bool(m["r2"] < 0.0),
        ))
    return rows


def per_crop(rows: list[dict]) -> list[dict]:
    out = []
    for crop in sorted({r["crop"] for r in rows}):
        sub = [r for r in rows if r["crop"] == crop]
        v = lambda k: np.array([r[k] for r in sub], dtype=float)
        out.append(dict(
            crop=crop, n_diseases=len(sub),
            fg_dice=float(v("fg_dice").mean()),
            fg_dice_sd=float(v("fg_dice").std()),
            mae=float(v("mae").mean()),
            r2=float(v("r2").mean()),
            r2_sd=float(v("r2").std()),
            bias=float(v("bias").mean()),
            n_neg_r2=int((v("r2") < 0).sum()),
        ))
    return out


def aggregate(rows: list[dict]) -> dict:
    v = lambda k: np.array([r[k] for r in rows], dtype=float)
    dice = v("fg_dice")
    r2 = v("r2")
    dlo, dhi = _boot_ci(dice)
    rlo, rhi = _boot_ci(r2)
    # crop-weighted mean: average the per-crop means, so a crop with many
    # diseases does not dominate (matches how the crop-shift LOCO is averaged).
    crop_means = np.array([c["fg_dice"] for c in per_crop(rows)])
    return dict(
        n_diseases=len(rows),
        fg_dice=float(dice.mean()), fg_dice_sd=float(dice.std()),
        fg_dice_ci=(dlo, dhi),
        fg_iou=float(v("fg_iou").mean()),
        mae=float(v("mae").mean()),
        r2=float(r2.mean()), r2_sd=float(r2.std()), r2_ci=(rlo, rhi),
        bias=float(v("bias").mean()),
        n_neg_r2=int((r2 < 0).sum()),
        n_worse=int(sum(r["worse_than_baseline"] for r in rows)),
        crop_weighted_dice=float(crop_means.mean()),
    )


def ref_aggregate(exp: str) -> dict | None:
    """Mean fg Dice / R2 over the LOCO folds of a reference experiment (E2/E5/E6)."""
    dices, r2s = [], []
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if not d.get("per_image"):
            continue
        dices.append(float(d["metrics"]["foreground_dice"]))
        r2s.append(float(d["metrics"]["r2"]))
    if not dices:
        return None
    return dict(exp=exp, label=REF_EXPS.get(exp, exp),
                n=len(dices), fg_dice=float(np.mean(dices)), r2=float(np.mean(r2s)))


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def markdown_report(rows, crops, agg, refs) -> str:
    L = []
    L.append("# Leave-disease-out (E8) analysis\n")
    L.append("Severity is the image-relative disease-pixel-proportion **proxy**. "
             "Each fold holds out one disease (58 total) while keeping its crop in "
             "training, so this isolates **disease shift** from the crop shift tested "
             "by E5/E6. We lead with **foreground Dice** (disease vs background); the "
             "held-out class has no training pixels, so per-class mIoU is 0 by "
             "construction and is not reported. The **baseline** predicts the held-out "
             "disease's mean severity; R² < 0 means *worse than guessing that disease's "
             "average*.\n")

    L.append("## Aggregate (unbiased average over 58 held-out diseases)\n")
    L.append("| metric | value |")
    L.append("|---|---|")
    L.append(f"| folds (diseases) | {agg['n_diseases']} |")
    L.append(f"| fg Dice | **{agg['fg_dice']:.3f}** ± {agg['fg_dice_sd']:.3f}  "
             f"(95% CI {agg['fg_dice_ci'][0]:.3f}–{agg['fg_dice_ci'][1]:.3f}) |")
    L.append(f"| fg IoU | {agg['fg_iou']:.3f} |")
    L.append(f"| severity MAE | {agg['mae']:.3f} |")
    L.append(f"| severity R² | **{agg['r2']:+.3f}** ± {agg['r2_sd']:.3f}  "
             f"(95% CI {agg['r2_ci'][0]:+.3f}–{agg['r2_ci'][1]:+.3f}) |")
    L.append(f"| severity bias | {agg['bias']:+.3f} |")
    L.append(f"| folds with R² < 0 | {agg['n_neg_r2']} / {agg['n_diseases']} |")
    L.append(f"| crop-weighted fg Dice | {agg['crop_weighted_dice']:.3f} |")
    L.append("")

    L.append("## Disease shift (E8) vs crop shift (E5/E6) vs in-domain (E2)\n")
    L.append("| condition | folds | fg Dice | severity R² |")
    L.append("|---|---|---|---|")
    L.append(f"| **disease shift (E8)** | {agg['n_diseases']} | {agg['fg_dice']:.3f} | {agg['r2']:+.3f} |")
    for exp in ("E2", "E5", "E6"):
        r = refs.get(exp)
        if r:
            L.append(f"| {r['label']} | {r['n']} | {r['fg_dice']:.3f} | {r['r2']:+.3f} |")
    L.append("")

    L.append("## Per crop (mean over the crop's held-out diseases)\n")
    L.append("| crop | diseases | fg Dice | MAE | R² | bias | R²<0 |")
    L.append("|---|---|---|---|---|---|---|")
    for c in sorted(crops, key=lambda c: c["fg_dice"]):
        L.append(f"| {c['crop']} | {c['n_diseases']} | {c['fg_dice']:.3f} ± {c['fg_dice_sd']:.3f} | "
                 f"{c['mae']:.3f} | {c['r2']:+.3f} ± {c['r2_sd']:.3f} | {c['bias']:+.3f} | {c['n_neg_r2']} |")
    L.append("")

    L.append("## Per disease (sorted by fg Dice)\n")
    L.append("| crop | disease | n | fg Dice | fg P | fg R | MAE | R² | bias | vs baseline |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: r["fg_dice"]):
        verdict = "**worse**" if r["worse_than_baseline"] else "better"
        L.append(f"| {r['crop']} | {r['disease']} | {r['n']} | {r['fg_dice']:.3f} | "
                 f"{r['fg_prec']:.3f} | {r['fg_rec']:.3f} | {r['mae']:.3f} | {r['r2']:+.3f} | "
                 f"{r['bias']:+.3f} | {verdict} |")
    L.append("")
    return "\n".join(L)


def figures(rows, crops, agg, refs, outdir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"[skip figures] matplotlib unavailable: {e}")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # 1. per-disease fg Dice, sorted, with the crop-shift mean for reference
    s = sorted(rows, key=lambda r: r["fg_dice"])
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(7.2, 12))
    ax.hlines(y, 0, [r["fg_dice"] for r in s], color="#9db4d0", lw=1.2)
    ax.plot([r["fg_dice"] for r in s], y, "o", ms=3.5, color="#2F5C99")
    ax.axvline(agg["fg_dice"], color="#C0433B", lw=1.5, label=f"LDO mean {agg['fg_dice']:.3f}")
    if refs.get("E5"):
        ax.axvline(refs["E5"]["fg_dice"], color="#2f8f5b", lw=1.5, ls="--",
                   label=f"crop-shift mean {refs['E5']['fg_dice']:.3f}")
    ax.set_yticks(y); ax.set_yticklabels([f"{r['crop']} · {r['disease']}" for r in s], fontsize=6)
    ax.set_xlabel("foreground Dice (held-out disease)")
    ax.set_title("E8 leave-disease-out: per-disease foreground Dice")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"ldo_dice_by_disease.{ext}", dpi=160)
    plt.close(fig)

    # 2. per-disease severity R2, sorted, zero line
    s = sorted(rows, key=lambda r: r["r2"])
    # 58 labels on one axis forced a 12-inch canvas, which is taller than the
    # page once scaled to 150 mm.  Two columns of 29 keep the type legible.
    half = (len(s) + 1) // 2
    halves = [s[:half], s[half:]]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 8.4))
    for ax, part in zip(axes, halves):
        y = np.arange(len(part))
        colors = ["#C0433B" if r["r2"] < 0 else "#2F5C99" for r in part]
        ax.barh(y, [r["r2"] for r in part], color=colors, height=0.8)
        ax.axvline(0, color="k", lw=1)
        ax.axvline(agg["r2"], color="#C0433B", lw=1.5, ls=":",
                   label=f"LDO mean {agg['r2']:+.3f}")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['crop']} · {r['disease']}" for r in part], fontsize=6.5)
        ax.set_ylim(-0.7, max(len(p) for p in halves) - 0.3)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("E8 leave-disease-out: per-disease severity R²", fontsize=10)
    fig.text(0.5, 0.012, "severity R² (red = worse than the disease-mean baseline)",
             ha="center", fontsize=8)
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"ldo_r2_by_disease.{ext}", dpi=160)
    plt.close(fig)

    # 3. trend: in-domain -> crop-shift -> disease-shift, fg Dice and R2
    order = [("E2", "in-domain"), ("E5", "crop shift"), ("E6", "crop shift\n(ConvNeXt-B)")]
    labels, dice_vals, r2_vals = [], [], []
    for exp, lab in order:
        r = refs.get(exp)
        if r:
            labels.append(f"{lab}\n({r['n']})"); dice_vals.append(r["fg_dice"]); r2_vals.append(r["r2"])
    labels.append(f"disease shift\n({agg['n_diseases']})")
    dice_vals.append(agg["fg_dice"]); r2_vals.append(agg["r2"])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = np.arange(len(labels))
    axes[0].plot(x, dice_vals, "-o", color="#2F5C99", lw=2, ms=6)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("foreground Dice"); axes[0].set_title("Localisation")
    axes[1].plot(x, r2_vals, "-o", color="#C0433B", lw=2, ms=6)
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("severity R²"); axes[1].set_title("Severity (R²<0 = worse than baseline)")
    fig.suptitle("Shift ladder: in-domain → crop shift → disease shift", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"ldo_vs_cropshift.{ext}", dpi=160)
    plt.close(fig)

    # 4. pooled predicted-vs-actual severity across all held-out diseases
    gt, pr = [], []
    for _, d in iter_ldo_evals():
        gt += [p["gt_sev"] for p in d["per_image"]]
        pr += [p["pred_sev"] for p in d["per_image"]]
    gt, pr = np.array(gt), np.array(pr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(gt, pr, s=4, alpha=0.2, edgecolors="none")
    hi = max(0.9, float(gt.max()))
    ax.plot([0, hi], [0, hi], "k--", lw=1)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("actual severity proxy"); ax.set_ylabel("predicted severity proxy")
    ax.set_title(f"E8 (all held-out diseases pooled)\nR²={_r2(gt, pr):+.3f}  MAE={np.mean(np.abs(gt - pr)):.3f}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"ldo_severity_scatter.{ext}", dpi=160)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/analysis")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    rows = load_folds()
    if not rows:
        raise SystemExit("no E8 LDO eval_test.json found")
    crops = per_crop(rows)
    agg = aggregate(rows)
    refs = {e: r for e in ("E2", "E5", "E6") if (r := ref_aggregate(e))}

    out = PROJECT_ROOT / args.out
    write_csv(out / "ldo_per_disease.csv", rows,
              ["crop", "disease", "n", "fg_dice", "fg_iou", "fg_prec", "fg_rec",
               "mae", "r2", "bias", "mean_gt", "mean_pred", "base_mae", "worse_than_baseline"])
    write_csv(out / "ldo_per_crop.csv", crops,
              ["crop", "n_diseases", "fg_dice", "fg_dice_sd", "mae", "r2", "r2_sd", "bias", "n_neg_r2"])
    (out / "ldo_report.md").write_text(markdown_report(rows, crops, agg, refs), encoding="utf-8")

    print(f"LDO folds: {len(rows)}   crops: {len(crops)}")
    print(f"fg Dice  {agg['fg_dice']:.3f} ± {agg['fg_dice_sd']:.3f}  "
          f"CI {agg['fg_dice_ci'][0]:.3f}-{agg['fg_dice_ci'][1]:.3f}")
    print(f"severity R² {agg['r2']:+.3f} ± {agg['r2_sd']:.3f}  "
          f"CI {agg['r2_ci'][0]:+.3f}-{agg['r2_ci'][1]:+.3f}   R²<0: {agg['n_neg_r2']}")
    for e, r in refs.items():
        print(f"ref {e}: fg Dice {r['fg_dice']:.3f}  R² {r['r2']:+.3f}  (n={r['n']})")
    print(f"wrote {out}/ldo_per_disease.csv, ldo_per_crop.csv, ldo_report.md")
    if not args.no_figures:
        figures(rows, crops, agg, refs, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
