#!/usr/bin/env python
"""RQ1 -- localisation: does the model *find* the disease, and is "hard" a property of the data?

Deliverables (all from local eval_test.json; no GPU, no pod):
  artifacts/analysis/rq1_localisation.csv     per condition: fg Dice/IoU/P/R + CI + trivial baseline
  artifacts/analysis/rq1_rank_stability.csv   pairwise Spearman of per-class difficulty across models
  docs/figures/rq1_dice_by_crop.{png,pdf}     per-crop fg Dice with per-fold CIs (crop shift)
  docs/figures/rq1_dice_by_disease.{png,pdf}  per-disease fg Dice with per-fold CIs (disease shift)
  docs/figures/rq1_rank_heatmap.{png,pdf}     the rank-correlation matrix

Notes:
  * fg Dice is disease-vs-background, so it stays valid when a class is held out
    (per-class mIoU goes to 0 by construction on LOCO/LDO -- do not use it).
  * "Trivial baseline" = predict *every* pixel diseased; Dice = 2f/(1+f) with f
    the mean disease fraction. Any model that cannot beat this is not localising.
  * The 9 LDO folds whose crop has only one disease are excluded from the disease-shift estimate: holding out that disease also removes the crop from training.
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IN_DOMAIN = {"E1": "U-Net / R34", "E2": "DeepLabV3+ / R50",
             "E3": "SegFormer / MiT-B2", "E4": "ConvNeXt-B"}
CROP_SHIFT = {"E5": "DeepLabV3+ / R50", "E6": "ConvNeXt-B"}
DISEASE_SHIFT = {"E8": "DeepLabV3+ / R50"}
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


def boot_ci(vals, n=5000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_exp(exp):
    """One record per fold for an experiment id."""
    out = []
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if not d.get("per_image"):
            continue
        fold = d["split"].get("fold")
        m = d["metrics"]
        gt = np.array([p["gt_sev"] for p in d["per_image"]], dtype=float)
        f = float(gt.mean())
        out.append(dict(
            exp=exp, fold=fold, n=len(gt),
            fg_dice=float(m["foreground_dice"]),
            fg_dice_lo=float(m["foreground_dice_ci"]["lo"]),
            fg_dice_hi=float(m["foreground_dice_ci"]["hi"]),
            fg_iou=float(m["foreground_iou"]),
            fg_prec=float(m["foreground_precision"]),
            fg_rec=float(m["foreground_recall"]),
            baseline_dice=2 * f / (1 + f) if f > 0 else 0.0,
            per_class_dice=np.array(m["per_class"]["dice"], dtype=float),
        ))
    return out


def condition_rows():
    rows = []
    # in-domain (one fold each)
    for exp, model in IN_DOMAIN.items():
        for r in load_exp(exp):
            rows.append(dict(condition="in-domain", model=model, **r))
    # pooled in-domain
    allind = [r for exp in IN_DOMAIN for r in load_exp(exp)]
    if allind:
        rows.append(dict(condition="in-domain", model="pooled (4 models)",
                         **{k: (np.nanmean([r[k] for r in allind]) if k != "per_class_dice" else None)
                            for k in ("fg_dice", "fg_dice_lo", "fg_dice_hi", "fg_iou",
                                      "fg_prec", "fg_rec", "baseline_dice")},
                         exp="pooled", fold=None, n=int(np.sum([r["n"] for r in allind])),
                         per_class_dice=None))
    for exp, model in CROP_SHIFT.items():
        for r in load_exp(exp):
            rows.append(dict(condition="crop shift", model=model, **r))
    for exp, model in DISEASE_SHIFT.items():
        for r in load_exp(exp):
            if r["fold"] in EXCLUDE_LDO:
                continue
            rows.append(dict(condition="disease shift", model=model, **r))
    return rows


def summarise(rows):
    out = []
    for (cond, model) in sorted({(r["condition"], r["model"]) for r in rows}):
        sub = [r for r in rows if r["condition"] == cond and r["model"] == model]
        dice = np.array([r["fg_dice"] for r in sub])
        base = np.array([r["baseline_dice"] for r in sub])
        lo, hi = boot_ci(dice)
        out.append(dict(
            condition=cond, model=model, n_folds=len(sub),
            fg_dice=float(dice.mean()), fg_dice_lo=lo, fg_dice_hi=hi,
            fg_iou=float(np.mean([r["fg_iou"] for r in sub])),
            fg_prec=float(np.mean([r["fg_prec"] for r in sub])),
            fg_rec=float(np.mean([r["fg_rec"] for r in sub])),
            baseline_dice=float(base.mean()),
            beats_baseline=bool(dice.mean() > base.mean()),
        ))
    return out


def rank_stability():
    """Pairwise Spearman of per-class dice across the in-domain models."""
    exps = list(IN_DOMAIN)
    pc = {}
    for exp in exps:
        recs = load_exp(exp)
        if recs:
            pc[exp] = recs[0]["per_class_dice"]
    pairs = []
    for i, a in enumerate(exps):
        for b in exps[i + 1:]:
            x, y = pc[a], pc[b]
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 5:
                continue
            xa, yb = x[mask], y[mask]
            rho = float(np.corrcoef(np.argsort(np.argsort(xa)), np.argsort(np.argsort(yb)))[0, 1])
            # bootstrap CI over classes
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(xa), size=(2000, len(xa)))
            boot = []
            for row in idx:
                xr, yr = xa[row], yb[row]
                boot.append(np.corrcoef(np.argsort(np.argsort(xr)), np.argsort(np.argsort(yr)))[0, 1])
            boot = np.array(boot)
            pairs.append(dict(model_a=f"{a} {IN_DOMAIN[a]}", model_b=f"{b} {IN_DOMAIN[b]}",
                              n_classes=int(mask.sum()), spearman=rho,
                              lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5))))
    return pairs, pc


def write_csv(path: Path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def figures(rows, pairs, pc, outdir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # per-crop (crop shift, E5)
    crop = sorted([r for r in rows if r["condition"] == "crop shift" and r["exp"] == "E5"],
                  key=lambda r: r["fg_dice"])
    ind = np.mean([r["fg_dice"] for r in rows if r["condition"] == "in-domain" and r["exp"] != "pooled"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    y = np.arange(len(crop))
    ax.errorbar([r["fg_dice"] for r in crop], y,
                xerr=[[r["fg_dice"] - r["fg_dice_lo"] for r in crop],
                      [r["fg_dice_hi"] - r["fg_dice"] for r in crop]],
                fmt="o", ms=5, color="#2F5C99", ecolor="#9db4d0", capsize=3)
    ax.axvline(ind, color="#C0433B", ls="--", lw=1.4, label=f"in-domain mean {ind:.3f}")
    ax.set_yticks(y); ax.set_yticklabels([r["fold"] for r in crop])
    ax.set_xlabel("foreground Dice (95% CI)")
    ax.set_title("RQ1 — per-crop localisation under crop shift (E5)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq1_dice_by_crop.{ext}", dpi=170)
    plt.close(fig)

    # per-disease (disease shift, E8 clean)
    dis = sorted([r for r in rows if r["condition"] == "disease shift"], key=lambda r: r["fg_dice"])
    fig, ax = plt.subplots(figsize=(7.2, 11))
    y = np.arange(len(dis))
    ax.errorbar([r["fg_dice"] for r in dis], y,
                xerr=[[r["fg_dice"] - r["fg_dice_lo"] for r in dis],
                      [r["fg_dice_hi"] - r["fg_dice"] for r in dis]],
                fmt="o", ms=4, color="#2F5C99", ecolor="#9db4d0", capsize=2, lw=1)
    ax.axvline(ind, color="#C0433B", ls="--", lw=1.4, label=f"in-domain mean {ind:.3f}")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['fold'].split('::')[0]} · {r['fold'].split('::')[1]}" for r in dis], fontsize=6)
    ax.set_xlabel("foreground Dice (95% CI)")
    ax.set_title("RQ1 — per-disease localisation under disease shift (E8, 49 clean folds)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq1_dice_by_disease.{ext}", dpi=160)
    plt.close(fig)

    # rank-stability heatmap
    exps = list(IN_DOMAIN)
    M = np.full((len(exps), len(exps)), np.nan)
    for i, a in enumerate(exps):
        for j, b in enumerate(exps):
            if a == b:
                M[i, j] = 1.0; continue
            for p in pairs:
                if {p["model_a"][:2], p["model_b"][:2]} == {a, b}:
                    M[i, j] = p["spearman"]
    fig, ax = plt.subplots(figsize=(7.0, 5.0), constrained_layout=True)
    im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(exps))); ax.set_xticklabels([IN_DOMAIN[e] for e in exps], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(exps))); ax.set_yticklabels([IN_DOMAIN[e] for e in exps], fontsize=8)
    for i in range(len(exps)):
        for j in range(len(exps)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.8 else "black", fontsize=8)
    ax.set_title("RQ1 — per-class difficulty rank correlation (in-domain)", fontsize=11)
    fig.colorbar(im, ax=ax, label="Spearman ρ")
    # constrained_layout reserves room for the title, so it cannot collide with
    # the colourbar (tight_layout mis-measured it and let the title run under the
    # colourbar's top tick label).
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq1_rank_heatmap.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main():
    rows = condition_rows()
    agg = summarise(rows)
    pairs, pc = rank_stability()
    out = PROJECT_ROOT / "artifacts" / "analysis"
    write_csv(out / "rq1_localisation.csv", agg,
              ["condition", "model", "n_folds", "fg_dice", "fg_dice_lo", "fg_dice_hi",
               "fg_iou", "fg_prec", "fg_rec", "baseline_dice", "beats_baseline"])
    write_csv(out / "rq1_rank_stability.csv", pairs,
              ["model_a", "model_b", "n_classes", "spearman", "lo", "hi"])
    print("RQ1 localisation:")
    for a in agg:
        print(f"  {a['condition']:14s} {a['model']:22s} n={a['n_folds']:2d}  "
              f"fgDice {a['fg_dice']:.3f} [{a['fg_dice_lo']:.3f},{a['fg_dice_hi']:.3f}]  "
              f"baseline {a['baseline_dice']:.3f}  beats={a['beats_baseline']}")
    print("Rank stability (in-domain):")
    for p in pairs:
        print(f"  {p['model_a']:20s} vs {p['model_b']:20s} rho={p['spearman']:+.3f} "
              f"[{p['lo']:+.3f},{p['hi']:+.3f}] n={p['n_classes']}")
    figures(rows, pairs, pc, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
