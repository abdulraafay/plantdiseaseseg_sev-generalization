#!/usr/bin/env python
"""Per-disease area-prediction errors (the severity proxy).

The predicted disease area (image-relative pixel proportion) is the severity
proxy. This script asks which diseases get that area wrong most often, and in
which direction (under- vs over-prediction).

Definitions
-----------
area error        = pred_sev - gt_sev          (signed, image-relative units)
|area error|      = abs(pred_sev - gt_sev)
relative error    = |pred_px - gt_px| / gt_px   (size-independent)
wrong (>0.10)     = fraction of images with |area error| > 0.10
wrong (>50%)      = fraction of images with relative error > 0.50
miss              = fraction of images with fg Dice < 0.10
over / under      = fraction with signed error > +0.05 / < -0.05

    uv run --with matplotlib python scripts/28_area_errors.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "artifacts" / "analysis"
FIG = ROOT / "docs" / "figures"


def load(fn: Path):
    rows = list(csv.DictReader(open(fn)))
    for r in rows:
        r["gt"] = float(r["gt_sev"]); r["pr"] = float(r["pred_sev"])
        r["gtpx"] = float(r["gt_px"]); r["prpx"] = float(r["pred_px"])
        r["d"] = float(r["fg_dice"])
        r["da"] = r["pr"] - r["gt"]; r["aa"] = abs(r["da"])
        r["relerr"] = abs(r["prpx"] - r["gtpx"]) / max(r["gtpx"], 1.0)
    return rows


def agg(rows, keyfn):
    by = defaultdict(list)
    for r in rows:
        by[keyfn(r)].append(r)
    out = []
    for key, rs in by.items():
        aa = np.array([r["aa"] for r in rs]); da = np.array([r["da"] for r in rs])
        rel = np.array([r["relerr"] for r in rs]); d = np.array([r["d"] for r in rs])
        gt = np.array([r["gt"] for r in rs])
        se = da.std(ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else 0.0
        out.append(dict(key=key, n=len(rs), mae=float(aa.mean()),
                        med_rel=float(np.median(rel)),
                        wrong_abs=float(np.mean(aa > 0.10)),
                        wrong_rel=float(np.mean(rel > 0.50)),
                        miss=float(np.mean(d < 0.10)), good=float(np.mean(d > 0.80)),
                        over=float(np.mean(da > 0.05)), under=float(np.mean(da < -0.05)),
                        bias=float(da.mean()), bias_se=float(se),
                        mean_gt=float(gt.mean())))
    return out


def combined_rank(recs):
    wa = -np.array([x["wrong_abs"] for x in recs])
    wr = -np.array([x["wrong_rel"] for x in recs])
    return wa.argsort().argsort() + wr.argsort().argsort()


def write_csv(path, recs, rank=None):
    cols = ["key", "n", "mae", "med_rel", "wrong_abs", "wrong_rel",
            "miss", "good", "over", "under", "bias", "bias_se", "mean_gt"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + (["combined_rank"] if rank is not None else []))
        for i, x in enumerate(recs):
            w.writerow([f"{x[c]:.4f}" if isinstance(x[c], float) else x[c] for c in cols]
                       + ([int(rank[i])] if rank is not None else []))
    print(f"wrote {path.relative_to(ROOT)}")


def main():
    e8 = agg(load(AN / "region_overlap_per_image_E8.csv"), lambda r: r["fold"])
    e6 = agg(load(AN / "region_overlap_per_image_E6.csv"), lambda r: r["crop"])
    e8.sort(key=lambda x: (-x["wrong_abs"]))
    e6.sort(key=lambda x: (-x["wrong_abs"]))
    rk = combined_rank(e8)
    write_csv(AN / "area_errors_per_disease_E8.csv", e8, rk)
    write_csv(AN / "area_errors_per_crop_E6.csv", e6)

    wa = np.array([x["wrong_abs"] for x in e8]); gt = np.array([x["mean_gt"] for x in e8])
    wr = np.array([x["wrong_rel"] for x in e8])
    print(f"\nE8: {len(e8)} diseases, {sum(x['n'] for x in e8)} images")
    print(f"  corr(wrong>0.10, mean GT severity) = {np.corrcoef(wa, gt)[0,1]:+.3f}")
    print(f"  corr(wrong>50%,  mean GT severity) = {np.corrcoef(wr, gt)[0,1]:+.3f}")

    # ---- figure -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = sorted(e8, key=lambda x: x["wrong_abs"] + x["wrong_rel"], reverse=True)[:15]
    lbl = [f"{x['key'].split('::')[0]} · {x['key'].split('::')[1]}" for x in top]
    y = np.arange(len(top))[::-1]
    over = np.array([x["over"] for x in top]); under = np.array([x["under"] for x in top])
    miss = np.array([x["miss"] for x in top])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 6.6),
                                   gridspec_kw={"width_ratios": [1.45, 1]})

    ax0.barh(y, -under, color="#3b6fb6", label="under-predicted (area too small)")
    ax0.barh(y, over, color="#c0392b", label="over-predicted (area too large)")
    ax0.scatter(miss, y, marker="D", color="black", zorder=5, s=32,
                label="Dice < 0.10 (missed)")
    ax0.axvline(0, color="0.3", lw=0.8)
    ax0.set_yticks(y); ax0.set_yticklabels(lbl, fontsize=8.5)
    ax0.set_xlabel("fraction of images")
    ax0.set_title("(a) Area-error direction — 15 worst diseases (E8)", fontsize=11)
    ax0.legend(fontsize=8, loc="lower right", framealpha=0.95)
    ax0.grid(axis="x", alpha=0.25)
    ax0.set_xlim(-1.02, 1.02)

    sc = ax1.scatter(gt, wa, c=[x["bias"] for x in e8], cmap="coolwarm",
                     vmin=-0.30, vmax=0.30, s=46, edgecolor="k", linewidth=0.4, zorder=4)
    ax1.axhline(np.median(wa), color="0.5", ls="--", lw=0.9)
    ax1.text(0.63, np.median(wa) + 0.012, f"median {np.median(wa):.2f}",
             fontsize=8, color="0.35")
    ax1.set_ylim(-0.02, 0.88)
    offsets = [(-8, 16), (-8, -18), (8, 4), (8, -8), (-8, 30), (8, 20)]
    for k, x in enumerate(sorted(e8, key=lambda z: -(z["wrong_abs"] + z["wrong_rel"]))[:6]):
        dx, dy = offsets[k]
        ax1.annotate(x["key"].split("::")[1][:22], (x["mean_gt"], x["wrong_abs"]),
                     fontsize=7.5, xytext=(dx, dy), textcoords="offset points",
                     ha="right" if dx < 0 else "left",
                     arrowprops=dict(arrowstyle="-", lw=0.5, color="0.55"))
    ax1.set_xlabel("mean ground-truth disease area (severity proxy)")
    ax1.set_ylabel("fraction of images with |area error| > 0.10", labelpad=2)
    ax1.set_title("(b) Absolute error scales with lesion size\n(colour = bias: red over, blue under)", fontsize=11)
    cb = fig.colorbar(sc, ax=ax1, pad=0.04); cb.set_label("mean signed area error", fontsize=8)
    ax1.grid(alpha=0.25)

    fig.suptitle("Which diseases get the disease area wrong most often? (disease shift, E8)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"area_errors.{ext}", dpi=170)
    plt.close(fig)
    print(f"wrote {(FIG / 'area_errors.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
