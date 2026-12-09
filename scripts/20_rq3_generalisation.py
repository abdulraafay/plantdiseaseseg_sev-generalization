#!/usr/bin/env python
"""RQ3 -- cross-crop / cross-disease generalisation: does the model break, where, and why?

Pure re-analysis of local eval_test.json + oracle_control.json + manifest.

Deliverables (artifacts/analysis/):
  rq3_shift_ladder.csv           in-domain -> crop shift -> disease shift (fg Dice, R2, CIs)
  rq3_paired_deltas.csv          paired in-domain(oracle) vs crop-shift per crop (Wilcoxon)
  rq3_variance_decomposition.csv how much of the severity error is crop vs disease vs image
  rq3_mechanism.csv              bias vs precision-recall gap (Spearman + logistic + sign agreement)
  rq3_sample_size.csv            images-per-disease vs performance (Spearman)
and figures (docs/figures/):
  rq3_shift_ladder.{png,pdf}
  rq3_dumbbell.{png,pdf}
  rq3_mechanism.{png,pdf}
  rq3_sample_size.{png,pdf}
  rq3_crop_disease_heatmap.{png,pdf}

Statistical choices: non-parametric (small n), bootstrap CIs over folds, effect sizes.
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


# ---------------------------------------------------------------- statistics
def boot_ci(vals, n=5000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1)
    # average ties
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    for i in np.where(cnt > 1)[0]:
        m = inv == i
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[m]), rankdata(y[m])
    return float(np.corrcoef(rx, ry)[0, 1])


def wilcoxon_signed_rank(d):
    d = np.asarray([x for x in d if np.isfinite(x) and x != 0], float)
    n = len(d)
    if n < 1:
        return float("nan"), float("nan")
    r = rankdata(np.abs(d))
    W = float(r[d > 0].sum())
    mu = n * (n + 1) / 4
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sd if sd > 0 else 0.0
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2))
    return W, float(p)


def logistic_fit(X, y, iters=100):
    X = np.asarray(X, float).reshape(-1, 1)
    X = np.hstack([np.ones((len(X), 1)), X])
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = np.clip(p * (1 - p), 1e-9, None)
        g = X.T @ (y - p) - 1e-3 * np.r_[0.0, b[1:]]  # tiny L2 on the slope
        H = (X * W[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


# ---------------------------------------------------------------- data loading
def load_exp(exp, exclude=None):
    out = []
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if not d.get("per_image"):
            continue
        fold = d["split"].get("fold")
        if exclude and fold in exclude:
            continue
        m = d["metrics"]
        gt = np.array([p["gt_sev"] for p in d["per_image"]], float)
        pr = np.array([p["pred_sev"] for p in d["per_image"]], float)
        out.append(dict(exp=exp, fold=fold, n=len(gt),
                        fg_dice=float(m["foreground_dice"]), r2=float(m["r2"]),
                        mae=float(m["mae"]), bias=float(m["bias"]),
                        prec=float(m["foreground_precision"]),
                        rec=float(m["foreground_recall"]),
                        gt=gt, pr=pr))
    return out


def shift_ladder():
    rows = []
    ind = [r for e in ("E1", "E2", "E3", "E4") for r in load_exp(e)]
    crop = load_exp("E5")
    dis = load_exp("E8", exclude=EXCLUDE_LDO)
    for label, sub in [("in-domain (pooled, 4 models)", ind),
                       ("crop shift (E5, DeepLabV3+/R50)", crop),
                       ("disease shift (E8, 49 clean)", dis)]:
        dice = np.array([r["fg_dice"] for r in sub]); r2 = np.array([r["r2"] for r in sub])
        dlo, dhi = boot_ci(dice); rlo, rhi = boot_ci(r2)
        rows.append(dict(condition=label, n=len(sub),
                         fg_dice=float(dice.mean()), fg_dice_lo=dlo, fg_dice_hi=dhi,
                         r2=float(r2.mean()), r2_lo=rlo, r2_hi=rhi,
                         n_neg_r2=int((r2 < 0).sum())))
    return rows, crop, dis


def paired_deltas(crop):
    orc = json.load(open(PROJECT_ROOT / "artifacts" / "oracle_control.json", encoding="utf-8"))["folds"]
    dd, dr = [], []
    rows = []
    for r in crop:
        c = r["fold"]
        if c not in orc:
            continue
        o = orc[c]["metrics"]
        dd.append(r["fg_dice"] - o["foreground_dice"])
        dr.append(r["r2"] - o["r2"])
        rows.append(dict(crop=c, fg_dice_oracle=o["foreground_dice"], fg_dice_loco=r["fg_dice"],
                         d_fg_dice=r["fg_dice"] - o["foreground_dice"],
                         r2_oracle=o["r2"], r2_loco=r["r2"], d_r2=r["r2"] - o["r2"]))
    Wd, pd = wilcoxon_signed_rank(dd)
    Wr, pr = wilcoxon_signed_rank(dr)
    summary = dict(n=len(rows), d_fg_dice=float(np.mean(dd)), d_fg_dice_med=float(np.median(dd)),
                   d_fg_dice_p=pd, d_r2=float(np.mean(dr)), d_r2_med=float(np.median(dr)), d_r2_p=pr)
    return rows, summary


def variance_decomposition(dis):
    gt = np.concatenate([r["gt"] for r in dis])
    pr = np.concatenate([r["pr"] for r in dis])
    crop = np.concatenate([[r["fold"].split("::")[0]] * r["n"] for r in dis])
    disease = np.concatenate([[r["fold"]] * r["n"] for r in dis])
    e = pr - gt
    gm = e.mean()
    # between-crop
    crops = np.unique(crop)
    n = len(e)
    ss_crop = sum(((e[crop == c].mean() - gm) ** 2) * (crop == c).sum() for c in crops)
    # between-disease within crop
    ss_dis = 0.0
    for c in crops:
        for d in np.unique(disease[crop == c]):
            m = disease == d
            ss_dis += ((e[m].mean() - e[crop == c].mean()) ** 2) * m.sum()
    ss_within = sum(((e[m] - e[m].mean()) ** 2).sum() for m in [disease == d for d in np.unique(disease)])
    ss_tot = ((e - gm) ** 2).sum()
    return dict(total_var=float(ss_tot / n),
                pct_crop=100 * ss_crop / ss_tot,
                pct_disease=100 * ss_dis / ss_tot,
                pct_image=100 * ss_within / ss_tot)


def mechanism(crop, dis):
    folds = crop + load_exp("E6") + dis
    # over-segmentation (recall > precision) => over-reporting (bias > 0)
    gap = np.array([r["rec"] - r["prec"] for r in folds])
    bias = np.array([r["bias"] for r in folds])
    rho = spearman(gap, bias)
    agree = int(np.sum(np.sign(gap) == np.sign(bias)))
    b = logistic_fit(gap, (bias > 0).astype(float))
    return folds, gap, bias, rho, agree, b


def within_disease():
    """R2 recomputed inside a single disease, so that telling diseases apart
    cannot inflate it.

    Crop shift (E5) folds are whole crops, so each fold's images are split by
    their disease label and R2 is computed per (crop, disease) group.  Disease
    shift (E8) folds are already one disease each.  Only groups with at least
    three images and non-zero severity variance are scoreable.
    """
    def r2(gt, pr):
        gt = np.asarray(gt, float); pr = np.asarray(pr, float)
        ss_tot = float(((gt - gt.mean()) ** 2).sum())
        if gt.size < 3 or ss_tot <= 0:
            return float("nan")
        return 1.0 - float(((gt - pr) ** 2).sum()) / ss_tot

    rows = []
    for exp, label, exclude in [
        ("E5", "crop shift (E5)", set()),
        ("E8", "disease shift (E8, 49 clean)", EXCLUDE_LDO),
    ]:
        vals, fold_means = [], []
        for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
            d = json.load(open(path, encoding="utf-8"))
            fold = d["split"].get("fold")
            if exclude and fold in exclude:
                continue
            per = d.get("per_image") or []
            if not per:
                continue
            fold_means.append(float(d["metrics"]["r2"]))
            by_dis = {}
            for im in per:
                by_dis.setdefault(im["disease"], []).append(im)
            for dis, ims in sorted(by_dis.items()):
                v = r2([i["gt_sev"] for i in ims], [i["pred_sev"] for i in ims])
                if np.isfinite(v):
                    vals.append(v)
        v = np.asarray(vals, float)
        rows.append(dict(condition=label, n_groups=len(v),
                         mean_r2=float(v.mean()), median_r2=float(np.median(v)),
                         mean_fold_r2=float(np.mean(fold_means))))
    return rows


def sample_size(dis):
    cm = json.load(open(PROJECT_ROOT / "artifacts" / "class_map.json", encoding="utf-8"))
    nimg = {f"{c['plant']}::{c['disease']}": c["num_images"] for c in cm["classes"]}
    rows = []
    for r in dis:
        if r["fold"] in nimg:
            rows.append(dict(crop=r["fold"].split("::")[0], disease=r["fold"].split("::")[1],
                             n_images=nimg[r["fold"]], fg_dice=r["fg_dice"], r2=r["r2"], bias=r["bias"]))
    ns = np.array([r["n_images"] for r in rows], float)
    return rows, spearman(ns, [r["fg_dice"] for r in rows]), spearman(ns, [r["r2"] for r in rows])


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def figures(ladder, pairs, crop, gap, bias, samp, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # 1. shift ladder
    labels = [r["condition"].split(" (")[0] for r in ladder]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    x = np.arange(len(ladder))
    axes[0].errorbar(x, [r["fg_dice"] for r in ladder],
                     yerr=[[r["fg_dice"] - r["fg_dice_lo"] for r in ladder],
                           [r["fg_dice_hi"] - r["fg_dice"] for r in ladder]],
                     fmt="-o", color="#2F5C99", capsize=4)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("foreground Dice"); axes[0].set_title("Localisation")
    axes[1].errorbar(x, [r["r2"] for r in ladder],
                     yerr=[[r["r2"] - r["r2_lo"] for r in ladder],
                           [r["r2_hi"] - r["r2"] for r in ladder]],
                     fmt="-o", color="#C0433B", capsize=4)
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("severity R²"); axes[1].set_title("Severity (R²<0 = worse than baseline)")
    fig.suptitle("RQ3 — shift ladder with 95% bootstrap CIs", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq3_shift_ladder.{ext}", dpi=170)
    plt.close(fig)

    # 2. dumbbell in-domain (oracle) vs crop-shift
    rows = sorted(pairs, key=lambda r: r["fg_dice_loco"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, r in enumerate(rows):
        ax.plot([r["fg_dice_oracle"], r["fg_dice_loco"]], [i, i], color="#bbb", lw=1.4, zorder=1)
    ax.scatter([r["fg_dice_oracle"] for r in rows], y, color="#2F8F5B", s=28, label="in-domain (oracle)", zorder=2)
    ax.scatter([r["fg_dice_loco"] for r in rows], y, color="#C0433B", s=28, label="new crop (LOCO)", zorder=2)
    ax.set_yticks(y); ax.set_yticklabels([r["crop"] for r in rows])
    ax.set_xlabel("foreground Dice")
    ax.set_title("RQ3 — localisation drop from in-domain to new crop")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq3_dumbbell.{ext}", dpi=170)
    plt.close(fig)

    # 3. mechanism
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(gap, bias, s=22, alpha=0.75, color="#2F5C99")
    ax.axhline(0, color="k", lw=1); ax.axvline(0, color="k", lw=1)
    b1, b0 = np.polyfit(gap, bias, 1)
    xs = np.array([float(gap.min()), float(gap.max())])
    ax.plot(xs, b0 + b1 * xs, ls="--", color="#C0433B", lw=1.3,
            label=f"fit: bias = {b0:+.2f} {b1:+.2f}·gap")
    ax.legend(fontsize=8)
    ax.set_xlabel("recall − precision gap"); ax.set_ylabel("severity bias (pred − gt)")
    ax.set_title("RQ3 — segmentation asymmetry predicts severity bias")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq3_mechanism.{ext}", dpi=170)
    plt.close(fig)

    # 4. sample size
    n = np.array([r["n_images"] for r in samp], float)
    d = np.array([r["fg_dice"] for r in samp], float)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(n, d, s=20, alpha=0.7, color="#2F5C99")
    ax.set_xlabel("images in the held-out disease"); ax.set_ylabel("foreground Dice")
    ax.set_title("RQ3 — is 'hard' just 'thin data'?")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq3_sample_size.{ext}", dpi=170)
    plt.close(fig)

    # 5. crop x disease heatmap (severity R2)
    from collections import defaultdict
    by_crop = defaultdict(list)
    for r in crop:
        by_crop[r["fold"].split("::")[0]].append(r)
    crops = sorted(by_crop, key=lambda c: np.mean([x["r2"] for x in by_crop[c]]))
    maxd = max(len(v) for v in by_crop.values())
    M = np.full((len(crops), maxd), np.nan)
    for i, c in enumerate(crops):
        for j, r in enumerate(sorted(by_crop[c], key=lambda x: -x["r2"])):
            M[i, j] = r["r2"]
    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(M, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(crops))); ax.set_yticklabels(crops, fontsize=8)
    ax.set_xticks(range(maxd)); ax.set_xticklabels([f"d{j+1}" for j in range(maxd)], fontsize=8)
    ax.set_xlabel("held-out disease (ranked within crop)"); ax.set_ylabel("crop")
    ax.set_title("RQ3 — severity R² by crop × disease (disease shift)")
    fig.colorbar(im, ax=ax, label="severity R²")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq3_crop_disease_heatmap.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main():
    ladder, crop, dis = shift_ladder()
    pairs, psum = paired_deltas(crop)
    vd = variance_decomposition(dis)
    folds, gap, bias, rho, agree, blog = mechanism(crop, dis)
    samp, rho_n_dice, rho_n_r2 = sample_size(dis)
    wd = within_disease()

    out = PROJECT_ROOT / "artifacts" / "analysis"
    write_csv(out / "rq3_shift_ladder.csv", ladder,
              ["condition", "n", "fg_dice", "fg_dice_lo", "fg_dice_hi", "r2", "r2_lo", "r2_hi", "n_neg_r2"])
    write_csv(out / "rq3_paired_deltas.csv", pairs,
              ["crop", "fg_dice_oracle", "fg_dice_loco", "d_fg_dice", "r2_oracle", "r2_loco", "d_r2"])
    write_csv(out / "rq3_variance_decomposition.csv", [vd], list(vd))
    write_csv(out / "rq3_mechanism.csv",
              [dict(n_folds=len(folds), spearman_gap_bias=rho, sign_agreement=agree,
                    sign_agreement_pct=100 * agree / len(folds),
                    logit_intercept=float(blog[0]), logit_slope=float(blog[1]))],
              ["n_folds", "spearman_gap_bias", "sign_agreement", "sign_agreement_pct",
               "logit_intercept", "logit_slope"])
    write_csv(out / "rq3_sample_size.csv", samp, ["crop", "disease", "n_images", "fg_dice", "r2", "bias"])
    write_csv(out / "rq3_within_disease.csv", wd,
              ["condition", "n_groups", "mean_r2", "median_r2", "mean_fold_r2"])

    print("RQ3 shift ladder:")
    for r in ladder:
        print(f"  {r['condition']:34s} n={r['n']:2d}  Dice {r['fg_dice']:.3f} "
              f"[{r['fg_dice_lo']:.3f},{r['fg_dice_hi']:.3f}]  R2 {r['r2']:+.3f} "
              f"[{r['r2_lo']:+.3f},{r['r2_hi']:+.3f}]  negR2={r['n_neg_r2']}")
    print(f"Paired in-domain(oracle)->crop-shift: dDice={psum['d_fg_dice']:+.3f} (med {psum['d_fg_dice_med']:+.3f}, "
          f"Wilcoxon p={psum['d_fg_dice_p']:.4f})  dR2={psum['d_r2']:+.3f} (med {psum['d_r2_med']:+.3f}, p={psum['d_r2_p']:.4f})")
    print(f"Variance of severity error: crop {vd['pct_crop']:.1f}%  disease {vd['pct_disease']:.1f}%  image {vd['pct_image']:.1f}%")
    print(f"Mechanism: Spearman(gap,bias)={rho:+.3f}  sign agreement {agree}/{len(folds)} "
          f"({100*agree/len(folds):.0f}%)  logit slope {blog[1]:+.2f}")
    print(f"Sample size: Spearman(n_images, Dice)={rho_n_dice:+.3f}  (n_images, R2)={rho_n_r2:+.3f}")
    for r in wd:
        print(f"Within-disease R2 -- {r['condition']:30s} groups={r['n_groups']:2d} "
              f"mean {r['mean_r2']:+.3f}  median {r['median_r2']:+.3f}  "
              f"(mean over folds {r['mean_fold_r2']:+.3f})")
    figures(ladder, pairs, crop, gap, bias, samp, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
