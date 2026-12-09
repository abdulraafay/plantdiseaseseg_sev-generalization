#!/usr/bin/env python
"""Generate the thesis result figures from the run artefacts.

    uv run --with matplotlib --with adjustText python scripts/11_plots.py

Reads  : runs/<id>/eval_test.json  and  runs/<id>/history.jsonl
Writes : docs/figures/fig*.pdf   (vector, for the thesis)
         docs/figures/fig*.png   (200 dpi, for slides)

Every figure is rebuilt from the frozen artefacts, so re-running after new
experiments land is safe and idempotent. Nothing here trains or evaluates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.6,
})

BLUE, ORANGE, GREEN, RED, GREY = "#3B6FB6", "#E08A3C", "#4C9A6A", "#C0433B", "#7A7A7A"

# the four in-domain (standard-split) reference runs, RQ1
IN_DOMAIN = {
    "U-Net / R34": "E1_unetr34_std_A2_T1_s0",
    "DeepLabV3+ / R50": "E2_dlv3r50_std_A2_T1_s0",
    "SegFormer / MiT-B2": "E3_segb2_std_A2_T1_s0",
    "ConvNeXt-B": "E4_cnxtb_std_A2_T1_s0",
}
IN_COLORS = [BLUE, ORANGE, GREEN, RED]
PRIMARY = "DeepLabV3+ / R50"          # the LOCO backbone
CONVNEXT = "ConvNeXt-B"                # the second LOCO backbone
PRIMARY_LOCO_PREFIX = "E5_dlv3r50_loco-"
CONVNEXT_LOCO_PREFIX = "E6_cnxtb_loco-"


# --------------------------------------------------------------------- helpers
def load(run_id: str) -> dict | None:
    p = RUNS / run_id / "eval_test.json"
    return json.loads(p.read_text()) if p.exists() else None


def metrics(run_id: str) -> dict | None:
    j = load(run_id)
    return j["metrics"] if j else None


def primary_loco_runs() -> list[str]:
    return sorted(p.name for p in RUNS.glob(PRIMARY_LOCO_PREFIX + "*")
                  if (p / "eval_test.json").exists())


def convnext_loco_runs() -> list[str]:
    return sorted(p.name for p in RUNS.glob(CONVNEXT_LOCO_PREFIX + "*")
                  if (p / "eval_test.json").exists())


def crop_of(run_id: str) -> str:
    return run_id.split("loco-")[1].split("_")[0]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def save(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


def annotate_bars(ax, bars, vals, fmt="{:.3f}", dy=0.01):
    lo, hi = ax.get_ylim()
    span = hi - lo
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + dy * span, fmt.format(v),
                ha="center", va="bottom", fontsize=9)


# ------------------------------------------------------------------- figure 01
def fig01_curves() -> None:
    """Training loss and validation Dice for the four in-domain runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (name, rid), c in zip(IN_DOMAIN.items(), IN_COLORS):
        if not (RUNS / rid / "history.jsonl").exists():
            continue
        h = [json.loads(l) for l in (RUNS / rid / "history.jsonl").read_text().splitlines() if l.strip()]
        it = [r["iteration"] for r in h]
        axes[0].plot(it, [r["loss"] for r in h], label=name, color=c, lw=1.6)
        axes[1].plot(it, [r["foreground_dice"] for r in h], label=name, color=c, lw=1.6)
    axes[0].set(xlabel="iteration", ylabel="training loss", title="Training loss")
    axes[1].set(xlabel="iteration", ylabel="validation foreground Dice", title="Validation Dice (training-domain)")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("In-domain convergence: four architectures, identical recipe", y=1.02)
    save(fig, "fig01_training_curves")


# ------------------------------------------------------------------- figure 02
def fig02_in_domain() -> None:
    """RQ1: in-domain performance of the four architectures."""
    names = list(IN_DOMAIN)
    m = [metrics(IN_DOMAIN[n]) for n in names]
    panels = [("foreground_dice", "fg Dice"), ("foreground_iou", "fg IoU"),
              ("mae", "severity MAE"), ("r2", "severity R²")]
    # 2x2 at roughly the 150 mm display width, so the type is not shrunk
    # to illegibility when Word scales the image down.
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.6), constrained_layout=True)
    for ax, (k, lab) in zip(axes.ravel(), panels):
        vals = [mm[k] for mm in m]
        bars = ax.bar(range(len(names)), vals, color=IN_COLORS, width=0.62)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
        ax.set_title(lab, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        annotate_bars(ax, bars, vals)
        ax.margins(y=0.20)
    fig.suptitle("In-domain (standard split, 1,153 test images): four architectures", y=1.02, fontsize=9)
    save(fig, "fig02_in_domain")


# ------------------------------------------------------------------- figure 03
def fig03_gap() -> None:
    """RQ3 headline: in-domain vs leave-one-crop-out, for both backbones."""
    in_primary = metrics(IN_DOMAIN[PRIMARY])
    in_convnext = metrics(IN_DOMAIN[CONVNEXT])
    loco_primary = [metrics(r) for r in primary_loco_runs()]
    loco_convnext = [metrics(r) for r in convnext_loco_runs()]
    panels = [("foreground_dice", "fg Dice"), ("mae", "severity MAE"), ("r2", "severity R²")]
    # stacked, one metric per row: three side-by-side panels at page width
    # shrank the 8 pt labels to about 4 pt.
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 6.9), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (k, lab) in zip(axes, panels):
        lo_primary = np.array([mm[k] for mm in loco_primary])
        lo_convnext = np.array([mm[k] for mm in loco_convnext])
        xs = [0, 1, 2, 3]
        vals = [in_primary[k], lo_primary.mean(), in_convnext[k], lo_convnext.mean()]
        for x, v, a in zip(xs, vals, [1.0, 0.35, 1.0, 0.35]):
            ax.bar([x], [v], color=BLUE if x % 2 == 0 else RED, width=0.62, alpha=a)
        ax.scatter(rng.normal(1, 0.05, len(lo_primary)), lo_primary, color=RED, s=24, zorder=3,
                   edgecolor="white", linewidth=0.5)
        ax.scatter(rng.normal(3, 0.05, len(lo_convnext)), lo_convnext, color=RED, s=24, zorder=3,
                   edgecolor="white", linewidth=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(["in-dom\n(E2)", "LOCO\n(E5, 14)", "in-dom\n(E4)", "LOCO\n(E6, 9)"],
                           fontsize=7.5)
        ax.set_title(lab, fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.margins(y=0.18)
        lo_, hi_ = ax.get_ylim()
        for x, v in zip(xs, vals):
            top = {1: max(v, lo_primary.max()), 3: max(v, lo_convnext.max())}.get(x, v)
            ax.text(x, top + 0.03 * (hi_ - lo_), f"{v:.3f}", ha="center", va="bottom", fontsize=7.5,
                    color=RED if x in (1, 3) else "black")
    fig.suptitle("Detection transfers; severity ranking does not — and a stronger backbone narrows, not closes, the gap", y=1.01, fontsize=9)
    save(fig, "fig03_in_domain_vs_loco")


# ------------------------------------------------------------------- figure 04
def fig04_per_crop() -> None:
    """RQ3 per-crop: bimodality and the negative-R² folds."""
    runs = primary_loco_runs()
    crops, dice, r2 = [], [], []
    for r in runs:
        mm = metrics(r)
        crops.append(crop_of(r)); dice.append(mm["foreground_dice"]); r2.append(mm["r2"])
    dice = np.array(dice); r2 = np.array(r2)
    order = np.argsort(dice)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    y = np.arange(len(crops))
    axes[0].barh(y, dice[order], color=[BLUE if v >= dice.mean() else GREY for v in dice[order]])
    axes[0].set_yticks(y); axes[0].set_yticklabels([crops[i] for i in order])
    axes[0].axvline(dice.mean(), color=RED, ls="--", lw=1)
    axes[0].set(xlabel="foreground Dice", title="Segmentation: 14 held-out crops")
    for i, v in enumerate(dice[order]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    axes[0].margins(x=0.18)

    o2 = np.argsort(r2)
    cols = [RED if v < 0 else GREEN for v in r2[o2]]
    axes[1].barh(y, r2[o2], color=cols)
    axes[1].set_yticks(y); axes[1].set_yticklabels([crops[i] for i in o2])
    axes[1].axvline(0, color="k", lw=1)
    axes[1].axvline(r2.mean(), color=RED, ls="--", lw=1)
    axes[1].set(xlabel="severity R²", title="Severity ranking: red = worse than predicting the mean")
    for i, v in enumerate(r2[o2]):
        axes[1].text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.2f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=8)
    axes[1].margins(x=0.22)
    fig.suptitle("Cross-crop generalisation is bimodal, not uniformly degraded", y=1.0)
    save(fig, "fig04_per_crop_loco")


# ------------------------------------------------------------------- figure 05
def fig05_mechanism() -> None:
    """The precision/recall asymmetry predicts the severity-bias sign."""
    pts = []
    for r in primary_loco_runs():
        mm = metrics(r)
        pts.append((mm["foreground_recall"] - mm["foreground_precision"], mm["bias"], crop_of(r), "E5"))
    for r in convnext_loco_runs():
        mm = metrics(r)
        pts.append((mm["foreground_recall"] - mm["foreground_precision"], mm["bias"], crop_of(r), "E6"))
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", lw=0.8)
    for tag, col, mk in [("E5", BLUE, "o"), ("E6", ORANGE, "s")]:
        sel = [p for p in pts if p[3] == tag]
        ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=72, color=col, marker=mk,
                   edgecolor="white", linewidth=0.8, zorder=3, label=f"{tag} ({len(sel)} folds)")
    slope, intercept = np.polyfit(xs, ys, 1)
    gx = np.linspace(xs.min(), xs.max(), 50)
    ax.plot(gx, slope * gx + intercept, color=RED, lw=1.6, ls="--", zorder=2)
    texts = []
    for x, yv, lab, tag in pts:
        texts.append(ax.text(x, yv, lab, fontsize=7.5,
                             color=BLUE if tag == "E5" else ORANGE))
    try:                                     # repel labels so the E5/E6 crop pairs do not collide
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5),
                    expand=(1.15, 1.4))
    except ImportError:                      # fallback: small offsets (may still overlap)
        for t in texts:
            x0, y0 = t.get_position()
            t.set_position((x0 + 0.006, y0 + 0.004))
    r = float(np.corrcoef(xs, ys)[0, 1])
    nsign = int((np.sign(xs) == np.sign(ys)).sum())
    ax.set(xlabel="recall − precision  (segmentation bias)",
           ylabel="severity bias  (predicted − true)",
           title=f"Conservative segmentation → under-reported severity\nPearson r = {r:+.2f},  sign agrees in {nsign}/{len(xs)} folds (E5 + E6)")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    save(fig, "fig05_precision_recall_bias")


# ------------------------------------------------------------------- figure 06
def fig06_calibration() -> None:
    """Per-image severity calibration: a fold that works vs one that fails."""
    cases = [("E5_dlv3r50_loco-Coffee_A2_T1_s0", "Coffee  (R² = +0.76)"),
             ("E5_dlv3r50_loco-Wheat_A2_T1_s0", "Wheat  (R² = −0.30)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (rid, title) in zip(axes, cases):
        j = load(rid)
        if j is None:
            continue
        gt = np.array([p["gt_sev"] for p in j["per_image"]])
        pr = np.array([p["pred_sev"] for p in j["per_image"]])
        ax.scatter(gt, pr, s=14, alpha=0.40, color=BLUE, edgecolor="none")
        lim = [0, max(gt.max(), pr.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1, label="perfect calibration")
        ax.set(xlim=lim, ylim=lim, xlabel="true severity", ylabel="predicted severity", title=title)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Severity calibration per image: good crop vs failing crop", y=1.02)
    save(fig, "fig06_calibration")


# ------------------------------------------------------------------- figure 07
def fig07_invariance() -> None:
    """Per-class difficulty is an architecture-invariant property."""
    base = load(IN_DOMAIN[PRIMARY])
    if base is None:
        return
    iou_b = np.array(base["metrics"]["per_class"]["iou"], dtype=float)
    others = [n for n in IN_DOMAIN if n != PRIMARY]
    fig, axes = plt.subplots(1, len(others), figsize=(13, 4.4))
    for ax, name in zip(axes, others):
        j = load(IN_DOMAIN[name])
        if j is None:
            continue
        iou_o = np.array(j["metrics"]["per_class"]["iou"], dtype=float)
        mask = (~np.isnan(iou_b)) & (~np.isnan(iou_o))
        mask[0] = False                      # drop background
        x, yv = iou_b[mask], iou_o[mask]
        rho = spearman(x, yv)
        ax.scatter(x, yv, s=22, alpha=0.6, color=BLUE, edgecolor="none")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
               xlabel="DeepLabV3+ per-class IoU",
               ylabel=f"{name} per-class IoU",
               title=f"{name}\nSpearman ρ = {rho:.2f}")
    fig.suptitle("Hard classes are hard for every architecture (58 disease classes, in-domain)", y=1.04)
    save(fig, "fig07_class_difficulty_invariance")


def fig08_rescue() -> None:
    """Per-crop: ConvNeXt rescues the primary backbone's negative-R² folds."""
    loco_primary = {crop_of(r): metrics(r) for r in primary_loco_runs()}
    loco_convnext = {crop_of(r): metrics(r) for r in convnext_loco_runs()}
    crops = sorted(loco_convnext, key=lambda c: loco_primary[c]["r2"])
    y = np.arange(len(crops))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.9), sharey=True)
    for ax, key, lab in [(axes[0], "r2", "severity R²"), (axes[1], "foreground_dice", "foreground Dice")]:
        for i, c in enumerate(crops):
            a, b = loco_primary[c][key], loco_convnext[c][key]
            ax.plot([a, b], [i, i], color=GREY, lw=1.5, zorder=1)
            ax.scatter([a], [i], color=BLUE, s=58, zorder=3, edgecolor="white", linewidth=0.6)
            ax.scatter([b], [i], color=ORANGE, s=58, zorder=3, edgecolor="white", linewidth=0.6)
        ax.set_xlabel(lab)
        ax.margins(x=0.14)
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_yticks(y); axes[0].set_yticklabels(crops)
    axes[0].set_title("Severity ranking: every negative fold crosses zero")
    axes[1].set_title("Detection: improved in every crop")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, label="E5 (DeepLabV3+/R50)"),
               Line2D([], [], marker="o", ls="", color=ORANGE, label="E6 (ConvNeXt-B)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.03), fontsize=11)
    fig.suptitle("A stronger backbone rescues all four negative-R² folds (9 shared crops)", y=1.0)
    save(fig, "fig08_backbone_rescue")


def main() -> None:
    print(f"reading runs from {RUNS}")
    print(f"writing figures to {OUT}")
    fig01_curves()
    fig02_in_domain()
    fig03_gap()
    fig04_per_crop()
    fig05_mechanism()
    fig06_calibration()
    fig07_invariance()
    fig08_rescue()
    print("done.")


if __name__ == "__main__":
    main()
