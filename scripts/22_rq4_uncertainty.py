#!/usr/bin/env python
"""RQ4 -- uncertainty & referral: does the model know when it is unsure?

Reads the local runs/*/uncertainty.json (E6 ConvNeXt-B, E9 DeepLabV3+ A0) -- no GPU.

Deliverables (artifacts/analysis/):
  rq4_auroc.csv           AUROC per score (entropy / neg_msp / variance), per model + CI
  rq4_referral.csv        OOD-detection precision/recall at a referral budget
  rq4_risk_coverage.csv   error kept as the least-confident fraction is referred
figures (docs/figures/):
  rq4_auroc.{png,pdf}
  rq4_enrichment.{png,pdf}
  rq4_risk_coverage.{png,pdf}
"""
from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = {"E6": "ConvNeXt-B (crop shift)", "E9": "DeepLabV3+ A0 (crop shift)"}
SCORES = ["entropy", "neg_msp", "variance"]


def boot_ci(vals, n=5000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load():
    out = defaultdict(list)
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / "*" / "uncertainty.json"))):
        exp = path.split("/")[-2].split("_")[0]
        out[exp].append(json.load(open(path, encoding="utf-8")))
    return out


def auroc_table(data):
    rows = []
    for exp, runs in sorted(data.items()):
        for s in SCORES:
            vals = [r["auroc"][s] for r in runs if s in r.get("auroc", {})]
            lo, hi = boot_ci(vals)
            rows.append(dict(model=MODEL.get(exp, exp), score=s, n_runs=len(vals),
                             auroc=float(np.mean(vals)), lo=lo, hi=hi))
    return rows


def referral_table(data):
    rows = []
    for exp, runs in sorted(data.items()):
        for s in SCORES:
            coverages = sorted({e["coverage"] for r in runs for e in r["referral"].get(s, [])})
            for c in coverages:
                ps = [e["precision"] for r in runs for e in r["referral"].get(s, []) if e["coverage"] == c]
                rs = [e["recall"] for r in runs for e in r["referral"].get(s, []) if e["coverage"] == c]
                if ps:
                    rows.append(dict(model=MODEL.get(exp, exp), score=s, coverage=c,
                                     precision=float(np.mean(ps)), recall=float(np.mean(rs))))
    return rows


def risk_coverage_table(data):
    rows = []
    for exp, runs in sorted(data.items()):
        coverages = sorted({e["coverage"] for r in runs for e in r["severity_error"].get("risk_coverage_entropy", [])})
        for c in coverages:
            ms = [e["mae_kept"] for r in runs for e in r["severity_error"].get("risk_coverage_entropy", [])
                  if e["coverage"] == c]
            if ms:
                rows.append(dict(model=MODEL.get(exp, exp), coverage=c, mae_kept=float(np.mean(ms))))
    return rows


def spearman_table(data):
    rows = []
    for exp, runs in sorted(data.items()):
        vals = [r["severity_error"]["spearman_entropy_vs_abs_error"] for r in runs
                if "spearman_entropy_vs_abs_error" in r.get("severity_error", {})]
        if vals:
            lo, hi = boot_ci(vals)
            rows.append(dict(model=MODEL.get(exp, exp), n_runs=len(vals),
                             spearman_entropy_abs_error=float(np.mean(vals)), lo=lo, hi=hi))
    return rows


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def figures(auroc, referral, risk, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # AUROC bars
    models = sorted({r["model"] for r in auroc})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(models)); w = 0.25
    for i, s in enumerate(SCORES):
        vals = [next((r["auroc"] for r in auroc if r["model"] == m and r["score"] == s), np.nan) for m in models]
        err = [[next((r["auroc"] - r["lo"] for r in auroc if r["model"] == m and r["score"] == s), np.nan) for m in models],
               [next((r["hi"] - r["auroc"] for r in auroc if r["model"] == m and r["score"] == s), np.nan) for m in models]]
        ax.bar(x + i * w, vals, w, yerr=err, capsize=3, label=s)
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x + w); ax.set_xticklabels(models, fontsize=8)
    ax.set_ylabel("AUROC (OOD vs in-domain)"); ax.set_ylim(0.4, 0.85)
    ax.set_title("RQ4 — can uncertainty flag out-of-domain cases?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq4_auroc.{ext}", dpi=170)
    plt.close(fig)

    # enrichment (referral precision/recall)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for m in models:
        for s, ls in [("entropy", "-"), ("neg_msp", "--")]:
            sub = sorted([r for r in referral if r["model"] == m and r["score"] == s], key=lambda r: r["coverage"])
            if sub:
                ax.plot([r["coverage"] for r in sub], [r["precision"] for r in sub], ls, marker="o", ms=3,
                        label=f"{m.split(' ')[0]} · {s}")
    ax.set_xlabel("referral coverage (fraction sent to a human)")
    ax.set_ylabel("precision of referral")
    ax.set_title("RQ4 — how concentrated are the errors?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq4_enrichment.{ext}", dpi=170)
    plt.close(fig)

    # risk-coverage
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for m in models:
        sub = sorted([r for r in risk if r["model"] == m], key=lambda r: r["coverage"])
        if sub:
            cov = [1 - r["coverage"] for r in sub]
            mae = [r["mae_kept"] for r in sub]
            base = next((r["mae_kept"] for r in sub if r["coverage"] == 0.0), np.nan)
            ax.plot(cov, mae, "-o", ms=4, label=f"{m.split(' ')[0]}")
            if np.isfinite(base):
                ax.axhline(base, color="#bbb", ls=":", lw=1)
    ax.set_xlabel("coverage kept (1 − referred)"); ax.set_ylabel("severity MAE on kept")
    ax.set_title("RQ4 — risk–coverage: MAE falls as unsure cases are referred")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"rq4_risk_coverage.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main():
    data = load()
    auroc = auroc_table(data)
    referral = referral_table(data)
    risk = risk_coverage_table(data)
    spear = spearman_table(data)
    out = PROJECT_ROOT / "artifacts" / "analysis"
    write_csv(out / "rq4_auroc.csv", auroc, ["model", "score", "n_runs", "auroc", "lo", "hi"])
    write_csv(out / "rq4_referral.csv", referral, ["model", "score", "coverage", "precision", "recall"])
    write_csv(out / "rq4_risk_coverage.csv", risk, ["model", "coverage", "mae_kept"])
    write_csv(out / "rq4_entropy_error_corr.csv", spear,
              ["model", "n_runs", "spearman_entropy_abs_error", "lo", "hi"])
    print("RQ4 AUROC:")
    for r in auroc:
        print(f"  {r['model']:28s} {r['score']:9s} {r['auroc']:.3f} [{r['lo']:.3f},{r['hi']:.3f}] (n={r['n_runs']})")
    print("Entropy vs abs severity error:", [(r['model'], round(r['spearman_entropy_abs_error'], 3)) for r in spear])
    figures(auroc, referral, risk, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
