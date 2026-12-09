#!/usr/bin/env python
"""Proxy-validity: is the image-relative severity *label* itself trustworthy?

Everything from the local manifest + annotation masks; no GPU, no pod.

Deliverables (artifacts/analysis/):
  proxy_leaf_fraction.csv   per-image leaf fraction (cached; computed from masks)
  proxy_distribution.csv    per-disease severity spread / skew / near-zero share
  proxy_confounds.csv       severity vs framing (leaf fraction), resolution, aspect
figures (docs/figures/):
  proxy_framing.{png,pdf}       severity vs how much leaf is in frame
  proxy_distribution.{png,pdf}  per-disease severity spread

PARKED 2026-10-16 -- do not report, cite or reuse without explicit confirmation:
  proxy_noise_floor.csv
    A label-noise "ceiling R2" from the near-duplicate clusters in the raw
    manifest -- images the model never saw and was never evaluated on, so it
    cannot bound a model R2. Kept for the record only.

Why it matters: if severity_gt tracks *framing* rather than disease, or if its own
noise floor is high, then apparent model "under-performance" may be a property of
the ruler, not the model.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.paths import data_root  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "artifacts" / "manifest.csv"
# via the shared helper, so $PLANTSEG_ROOT / .cloud_env are honoured on a pod
DATASET = data_root()


def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a)); r[order] = np.arange(1, len(a) + 1)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    for i in np.where(cnt > 1)[0]:
        m = inv == i; r[m] = r[m].mean()
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(rankdata(x[m]), rankdata(y[m]))[0, 1])


def leaf_fractions(rows):
    """Compute (and cache) the fraction of each image's pixels that are leaf (non-background)."""
    cache = PROJECT_ROOT / "artifacts" / "analysis" / "proxy_leaf_fraction.csv"
    if cache.exists():
        d = {r["name"]: float(r["leaf_fraction"]) for r in csv.DictReader(open(cache))}
        if len(d) >= len(rows):
            return d
    try:
        from PIL import Image
    except Exception as e:
        print(f"[leaf fraction skipped] PIL unavailable: {e}")
        return {}
    d = {}
    for i, r in enumerate(rows):
        mp = DATASET / r["mask_path"]
        if not mp.exists():
            continue
        try:
            arr = np.array(Image.open(mp))
        except Exception:
            continue
        total = arr.size
        leaf = int(np.count_nonzero(arr))  # non-background
        d[r["name"]] = leaf / total if total else float("nan")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["name", "leaf_fraction"])
        for k, v in d.items():
            w.writerow([k, round(v, 6)])
    return d


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def main():
    rows = list(csv.DictReader(open(MANIFEST)))
    sev = np.array([float(r["severity_gt"]) for r in rows])
    crops = [r["plant"] for r in rows]
    diseases = [f"{r['plant']}::{r['disease']}" for r in rows]

    # --- confounds (note: masks annotate only disease, so leaf area -- and thus a
    # framing-normalised severity -- is not available; resolution/aspect proxy framing)
    resw = np.array([float(r["res_w"]) for r in rows])
    resh = np.array([float(r["res_h"]) for r in rows])
    aspect = np.array([float(r["aspect"]) for r in rows])

    conf = [dict(variable="res_w", spearman_vs_severity=spearman(sev, resw), n=len(sev)),
            dict(variable="res_h", spearman_vs_severity=spearman(sev, resh), n=len(sev)),
            dict(variable="aspect", spearman_vs_severity=spearman(sev, aspect), n=len(sev))]

    # --- distribution per disease
    by_dis = defaultdict(list)
    for s, d in zip(sev, diseases):
        by_dis[d].append(s)
    dist = []
    for d, v in sorted(by_dis.items()):
        v = np.array(v)
        dist.append(dict(crop=d.split("::")[0], disease=d.split("::")[1], n=len(v),
                         mean=float(v.mean()), sd=float(v.std()),
                         skew=float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-12)),
                         frac_below_0p05=float((v < 0.05).mean())))

    # --- noise floor from near-duplicate clusters
    # PARKED 2026-10-16 -- not reported; the clusters are never evaluated by the
    # model, so this cannot bound a model R2. See the module docstring.
    clus = defaultdict(list)
    for r, s in zip(rows, sev):
        key = r.get("dup_cluster_id") or r.get("cluster_id")
        if key and key not in ("-1", ""):
            clus[key].append(s)
    within = [float(np.var(v, ddof=1)) for v in clus.values() if len(v) >= 2]
    total_var = float(np.var(sev))
    noise = float(np.mean(within)) if within else float("nan")
    noise_floor = dict(n_dup_clusters=sum(1 for v in clus.values() if len(v) >= 2),
                       n_images_in_dups=int(sum(len(v) for v in clus.values() if len(v) >= 2)),
                       total_var=total_var, within_dup_var=noise,
                       implied_ceiling_r2=1 - noise / total_var if total_var > 0 else float("nan"))

    out = PROJECT_ROOT / "artifacts" / "analysis"
    write_csv(out / "proxy_distribution.csv", dist,
              ["crop", "disease", "n", "mean", "sd", "skew", "frac_below_0p05"])
    write_csv(out / "proxy_confounds.csv", conf, ["variable", "spearman_vs_severity", "n"])
    write_csv(out / "proxy_noise_floor.csv", [noise_floor], list(noise_floor))

    print("Proxy confounds (Spearman vs severity):")
    for c in conf:
        print(f"  {c['variable']:14s} rho={c['spearman_vs_severity']:+.3f}  (n={c['n']})")
    print(f"Noise floor: within-dup var={noise:.4f}  total var={total_var:.4f}  "
          f"implied ceiling R2={noise_floor['implied_ceiling_r2']:+.3f}  "
          f"({noise_floor['n_dup_clusters']} clusters, {noise_floor['n_images_in_dups']} imgs)")
    print(f"Severity: mean={sev.mean():.3f}  median={np.median(sev):.3f}  "
          f"frac<0.05={np.mean(sev<0.05):.2f}  frac>0.5={np.mean(sev>0.5):.2f}")

    # --- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    figdir = PROJECT_ROOT / "docs" / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.hist(sev, bins=40, color="#2F5C99", alpha=0.85)
    ax.axvline(float(np.mean(sev)), color="#C0433B", lw=1.4, label=f"mean {np.mean(sev):.3f}")
    ax.axvline(float(np.median(sev)), color="#2F8F5B", lw=1.4, ls="--", label=f"median {np.median(sev):.3f}")
    ax.set_xlabel("severity proxy (disease-pixel proportion)")
    ax.set_ylabel("images")
    ax.set_title(f"Proxy severity distribution  ({np.mean(sev<0.05)*100:.0f}% below 0.05)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"proxy_framing.{ext}", dpi=170)
    plt.close(fig)

    order = sorted(dist, key=lambda d: d["mean"])
    fig, ax = plt.subplots(figsize=(7, 10))
    y = np.arange(len(order))
    ax.errorbar([d["mean"] for d in order], y, xerr=[d["sd"] for d in order],
                fmt="o", ms=3, color="#2F5C99", ecolor="#9db4d0", capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([f"{d['crop']} · {d['disease']}" for d in order], fontsize=6)
    ax.set_xlabel("severity proxy (mean ± SD)")
    ax.set_title("Proxy severity distribution per disease")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"proxy_distribution.{ext}", dpi=160)
    plt.close(fig)
    print(f"wrote figures to {figdir}")


if __name__ == "__main__":
    main()
