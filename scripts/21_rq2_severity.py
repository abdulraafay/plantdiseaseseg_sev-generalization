#!/usr/bin/env python
"""RQ2 -- severity: how wrong is the number, and is it an artefact of the proxy?

Pure re-analysis of local eval_test.json + manifest.

Deliverables (artifacts/analysis/):
  rq2_severity.csv          per condition: MAE / R2 / bias + CIs, vs the baseline
  rq2_baseline_ladder.csv   pooled disease-shift: variance explained by crop / disease / model
  rq2_calibration.csv       slope, intercept, ECE, Brier per condition
figures (docs/figures/):
  rq2_severity_scatter.{png,pdf}
  rq2_bland_altman.{png,pdf}
  rq2_calibration.{png,pdf}

PARKED 2026-10-16 -- do not report, cite or reuse without explicit confirmation:
  rq2_ceiling.csv, rq2_ceiling.{png,pdf}
    A label-noise "ceiling" built from the near-duplicate clusters in the *raw*
    manifest. Those clusters are images the model never saw and was never
    evaluated on, so the number cannot bound a model R2. The `ceiling()` helper
    below is also unsound as written: it takes the noise from the full manifest
    but the total variance from the evaluated records -- two different
    populations in one ratio. Kept for the record only.

Severity is the image-relative disease-pixel-proportion *proxy*. Agreement (Bland-Altman)
is the honest "over/under-report" picture; R2 alone hides it.
"""
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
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


def boot_ci(vals, n=5000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def r2(gt, pr):
    ss = np.sum((gt - pr) ** 2); st = np.sum((gt - gt.mean()) ** 2)
    return 1 - ss / st if st > 0 else float("nan")


def load_exp(exp, exclude=None):
    out = []
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / f"{exp}_*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if not d.get("per_image"):
            continue
        fold = d["split"].get("fold")
        if exclude and fold in exclude:
            continue
        gt = np.array([p["gt_sev"] for p in d["per_image"]], float)
        pr = np.array([p["pred_sev"] for p in d["per_image"]], float)
        out.append(dict(fold=fold, crop=(fold.split("::")[0] if fold else "all"), gt=gt, pr=pr))
    return out


def pooled(records):
    gt = np.concatenate([r["gt"] for r in records])
    pr = np.concatenate([r["pr"] for r in records])
    return gt, pr


def severity_table(conds):
    rows = []
    for label, recs in conds:
        gt, pr = pooled(recs)
        # per-fold metrics then bootstrap over folds
        maes = [float(np.mean(np.abs(r["gt"] - r["pr"]))) for r in recs]
        biases = [float(np.mean(r["pr"] - r["gt"])) for r in recs]
        r2s = [r2(r["gt"], r["pr"]) for r in recs]
        mlo, mhi = boot_ci(maes); rlo, rhi = boot_ci(r2s); blo, bhi = boot_ci(biases)
        # baseline: per fold, predict that fold's mean (disease/crop mean)
        base_maes = [float(np.mean(np.abs(r["gt"] - r["gt"].mean()))) for r in recs]
        rows.append(dict(condition=label, n_folds=len(recs), n_images=len(gt),
                         mae=float(np.mean(maes)), mae_lo=mlo, mae_hi=mhi,
                         r2=float(np.nanmean(r2s)), r2_lo=rlo, r2_hi=rhi,
                         bias=float(np.mean(biases)), bias_lo=blo, bias_hi=bhi,
                         baseline_mae=float(np.mean(base_maes)),
                         delta_mae=float(np.mean(maes) - np.mean(base_maes))))
    return rows


def baseline_ladder(recs):
    gt = np.concatenate([r["gt"] for r in recs])
    pr = np.concatenate([r["pr"] for r in recs])
    crop = np.concatenate([[r["crop"]] * len(r["gt"]) for r in recs])
    disease = np.concatenate([[r["fold"]] * len(r["gt"]) for r in recs])
    tot = np.sum((gt - gt.mean()) ** 2)

    def pred_r2(p):
        return 1 - np.sum((gt - p) ** 2) / tot

    g = np.full_like(gt, gt.mean())
    c = np.array([gt[crop == x].mean() for x in crop])
    d = np.array([gt[disease == x].mean() for x in disease])
    return [dict(predictor="global mean", r2=float(pred_r2(g))),
            dict(predictor="crop mean", r2=float(pred_r2(c))),
            dict(predictor="disease mean", r2=float(pred_r2(d))),
            dict(predictor="model", r2=float(pred_r2(pr)))]


def calibration(recs):
    gt, pr = pooled(recs)
    b, a = np.polyfit(pr, gt, 1)  # gt ~ a + b*pr
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(pr, bins) - 1, 0, 9)
    ece = 0.0
    for k in range(10):
        m = idx == k
        if m.sum() > 0:
            ece += (m.mean()) * abs(gt[m].mean() - pr[m].mean())
    brier = float(np.mean((pr - gt) ** 2))
    return dict(slope=float(b), intercept=float(a), ece=float(ece), brier=brier, n=len(gt))


def ceiling(recs):
    """PARKED 2026-10-16 -- do not use without confirmation (see module docstring).

    Label-noise floor from near-duplicate clusters; "achievable" ceiling R2.
    Unreliable: the near-duplicate clusters are never evaluated by the model, and
    the ratio mixes two populations (noise from the manifest, total variance from
    `recs`). Retained for the record; not reported anywhere.
    """
    import csv as _csv
    rows = list(_csv.DictReader(open(PROJECT_ROOT / "artifacts" / "manifest.csv")))
    clus = defaultdict(list)
    for r in rows:
        key = r.get("dup_cluster_id") or r.get("cluster_id")
        if key and key not in ("-1", ""):
            clus[key].append(float(r["severity_gt"]))
    within = [np.var(v, ddof=1) for v in clus.values() if len(v) >= 2]
    gt = np.concatenate([r["gt"] for r in recs])
    total_var = float(np.var(gt))
    noise = float(np.mean(within)) if within else float("nan")
    model_r2 = r2(*pooled(recs))
    ceil = 1 - noise / total_var if total_var > 0 else float("nan")
    return dict(n_dup_clusters=sum(1 for v in clus.values() if len(v) >= 2),
                total_var=total_var, noise_var=noise,
                ceiling_r2=ceil, model_r2=float(model_r2),
                pct_of_ceiling=100 * model_r2 / ceil if ceil and np.isfinite(ceil) and ceil > 0 else float("nan"))


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def figures(conds, ladder, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    n = len(conds)
    # 1. scatter predicted vs true
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.4), squeeze=False)
    for ax, (label, recs) in zip(axes[0], conds):
        gt, pr = pooled(recs)
        ax.scatter(gt, pr, s=4, alpha=0.2, edgecolors="none")
        hi = max(0.9, float(gt.max()))
        ax.plot([0, hi], [0, hi], "k--", lw=1)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("actual severity"); ax.set_ylabel("predicted severity")
        ax.set_title(f"{label}\nR²={r2(gt, pr):+.3f}  MAE={np.mean(np.abs(gt - pr)):.3f}", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq2_severity_scatter.{ext}", dpi=170)
    plt.close(fig)

    # 2. Bland-Altman
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.4), squeeze=False)
    for ax, (label, recs) in zip(axes[0], conds):
        gt, pr = pooled(recs)
        mean = (gt + pr) / 2; diff = pr - gt
        b = diff.mean(); sd = diff.std()
        ax.scatter(mean, diff, s=4, alpha=0.2, edgecolors="none")
        ax.axhline(b, color="#2F5C99", lw=1.3, label=f"bias {b:+.3f}")
        ax.axhline(b + 1.96 * sd, color="#C0433B", ls="--", lw=1)
        ax.axhline(b - 1.96 * sd, color="#C0433B", ls="--", lw=1, label="±1.96 SD")
        ax.set_xlabel("mean(actual, predicted)"); ax.set_ylabel("predicted − actual")
        ax.set_title(label, fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("RQ2 — agreement (Bland–Altman): bias and limits of agreement", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq2_bland_altman.{ext}", dpi=170)
    plt.close(fig)

    # 3. reliability
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for label, recs in conds:
        gt, pr = pooled(recs)
        bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pr, bins) - 1, 0, 9)
        xs, ys = [], []
        for k in range(10):
            m = idx == k
            if m.sum() >= 5:
                xs.append(pr[m].mean()); ys.append(gt[m].mean())
        ax.plot(xs, ys, "-o", ms=4, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("predicted severity"); ax.set_ylabel("observed severity")
    ax.set_title("RQ2 — reliability / calibration"); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq2_calibration.{ext}", dpi=170)
    plt.close(fig)

    # 4. baseline ladder
    fig, ax = plt.subplots(figsize=(6, 4.2))
    names = [d["predictor"] for d in ladder]; vals = [d["r2"] for d in ladder]
    colors = ["#bbb", "#9db4d0", "#2F8F5B", "#C0433B"]
    ax.bar(range(len(names)), vals, color=colors)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("R²"); ax.set_title("RQ2 — baseline ladder (pooled disease shift)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq2_ceiling.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main():
    conds = [("in-domain", load_exp("E2")),
             ("crop shift", load_exp("E5")),
             ("disease shift", load_exp("E8", exclude=EXCLUDE_LDO))]
    rows = severity_table(conds)
    ladder = baseline_ladder(conds[2][1])
    cal = {label: calibration(recs) for label, recs in conds}
    ceil = ceiling(conds[2][1])

    out = PROJECT_ROOT / "artifacts" / "analysis"
    write_csv(out / "rq2_severity.csv", rows,
              ["condition", "n_folds", "n_images", "mae", "mae_lo", "mae_hi", "r2", "r2_lo", "r2_hi",
               "bias", "bias_lo", "bias_hi", "baseline_mae", "delta_mae"])
    write_csv(out / "rq2_baseline_ladder.csv", ladder, ["predictor", "r2"])
    write_csv(out / "rq2_calibration.csv",
              [dict(condition=k, **v) for k, v in cal.items()],
              ["condition", "slope", "intercept", "ece", "brier", "n"])
    write_csv(out / "rq2_ceiling.csv", [ceil], list(ceil))

    print("RQ2 severity:")
    for r in rows:
        print(f"  {r['condition']:14s} MAE {r['mae']:.3f} [{r['mae_lo']:.3f},{r['mae_hi']:.3f}]  "
              f"R2 {r['r2']:+.3f} [{r['r2_lo']:+.3f},{r['r2_hi']:+.3f}]  bias {r['bias']:+.3f}  "
              f"baselineMAE {r['baseline_mae']:.3f}")
    print("Baseline ladder (disease shift):", ", ".join(f"{d['predictor']}={d['r2']:+.3f}" for d in ladder))
    print("Calibration:", {k: round(v['slope'], 2) for k, v in cal.items()})
    print(f"Ceiling: noise_var={ceil['noise_var']:.4f} total_var={ceil['total_var']:.4f} "
          f"ceiling_R2={ceil['ceiling_r2']:+.3f} model_R2={ceil['model_r2']:+.3f} "
          f"({ceil['pct_of_ceiling']:.0f}% of ceiling)")
    figures(conds, ladder, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
