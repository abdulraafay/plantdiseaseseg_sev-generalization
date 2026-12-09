#!/usr/bin/env python
"""Cross-crop analysis of the LOCO results -- reviewer-facing tables and figures.

Answers the supervisor's request for a per-crop analysis: Dice/IoU, MAE, R2,
a formal crop-mean baseline, predicted-vs-actual severity, and over/under-
estimation, plus the aggregate across crops.

Everything here is read from the ``eval_test.json`` files that each LOCO run
already wrote (``per_image`` carries ``gt_sev`` / ``pred_sev``), so it needs no
GPU and no dataset. It runs on the laptop.

Each *experiment* is one model + one augmentation rung, so the grouping is by
experiment id, not by model: E5 is DeepLabV3+ at A2, E9 is the same model at A0
on a six-fold subset. Grouping by model would silently pool the two and double
count the shared folds.

Severity is an image-relative disease-pixel-proportion *proxy*: the fraction of
an image's pixels that are diseased. All MAE/R2 numbers below refer to that
proxy, not to a leaf-area severity measurement.

Outputs (under ``artifacts/analysis/``):
  per_fold.csv      one row per (experiment, held-out crop)
  aggregate.csv     one row per experiment
  report.md         the tables, ready to paste into the dissertation
and figures under ``docs/figures/``:
  cross_crop_severity_scatter.{png,pdf}
  cross_crop_r2_by_crop.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = {
    "dlv3r50": "DeepLabV3+ / R50",
    "cnxtb": "ConvNeXt-B",
    "segb2": "SegFormer / MiT-B2",
    "unetr34": "U-Net / R34",
    "emsam": "EMSAM (SAM-B)",
    "emsam2": "EMSAM-2 (SAM-B)",
}

# The thesis's cross-crop per-crop figure shows the four arms it discusses:
# the primary DeepLabV3+ run at A2, the ConvNeXt-B robustness run, and the two
# augmentation rungs on the six-crop subset.  E10 is the from-scratch control
# and belongs in Table 4.6, not in a per-crop bar chart beside pretrained runs.
DEFAULT_EXPS = "E5,E6,E9,E9a"


def _r2(gt: np.ndarray, pr: np.ndarray) -> float:
    ss_res = float(np.sum((gt - pr) ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def iter_loco_evals():
    """(run_id, eval dict) for every LOCO run with an eval_test.json on disk."""
    for path in sorted(glob.glob(str(PROJECT_ROOT / "runs" / "*" / "eval_test.json"))):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("split", {}).get("name") == "loco" and d.get("per_image"):
            yield d["run_id"], d


def load_folds(exp_filter: set[str] | None = None) -> list[dict]:
    rows: list[dict] = []
    for run_id, d in iter_loco_evals():
        parts = run_id.split("_")
        exp, arch_tag, aug = parts[0], parts[1], parts[3]
        if exp_filter and exp not in exp_filter:
            continue
        gt = np.array([x["gt_sev"] for x in d["per_image"]], dtype=float)
        pr = np.array([x["pred_sev"] for x in d["per_image"]], dtype=float)
        m = d["metrics"]

        # The formal baseline predicts the held-out crop's mean severity. A
        # constant predictor has R2 = 0 by construction and MAE = the mean
        # absolute deviation of the crop's severity; a model with R2 < 0 is
        # therefore *worse than guessing that crop's average*.
        base_pred = float(gt.mean())
        base_mae = float(np.mean(np.abs(gt - base_pred)))

        rows.append(dict(
            exp=exp,
            model=MODEL_NAME.get(arch_tag, arch_tag),
            aug=aug,
            label=f"{exp}: {MODEL_NAME.get(arch_tag, arch_tag)} [{aug}]",
            fold=d["split"].get("fold"),
            n=len(gt),
            fg_dice=float(m["foreground_dice"]),
            fg_iou=float(m["foreground_iou"]),
            fg_prec=float(m["foreground_precision"]),
            fg_rec=float(m["foreground_recall"]),
            mae=float(m["mae"]),
            r2=float(m["r2"]),
            bias=float(m["bias"]),
            mean_gt=base_pred,
            mean_pred=float(pr.mean()),
            over_frac=float(np.mean(pr > gt)),
            base_mae=base_mae,
            d_mae=float(m["mae"]) - base_mae,
            worse_than_baseline=bool(m["r2"] < 0.0),
        ))
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    out = []
    for exp in sorted({r["exp"] for r in rows}):
        sub = [r for r in rows if r["exp"] == exp]

        def ms(k):
            v = np.array([r[k] for r in sub], dtype=float)
            return float(v.mean()), float(v.std())

        fg_d, fg_ds = ms("fg_dice")
        fg_i, fg_is = ms("fg_iou")
        ma, mas = ms("mae")
        r2, r2s = ms("r2")
        bi, _ = ms("bias")
        out.append(dict(
            exp=exp, label=sub[0]["label"], n_folds=len(sub),
            fg_dice=fg_d, fg_dice_sd=fg_ds, fg_iou=fg_i, fg_iou_sd=fg_is,
            mae=ma, mae_sd=mas, r2=r2, r2_sd=r2s, bias=bi,
            n_neg_r2=sum(1 for r in sub if r["r2"] < 0),
            n_worse=sum(1 for r in sub if r["worse_than_baseline"]),
        ))
    return out


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 6) if isinstance(r.get(c), float) else r.get(c)) for c in cols})


def markdown_report(rows: list[dict], agg: list[dict]) -> str:
    L: list[str] = []
    L.append("# Cross-crop (LOCO) analysis\n")
    L.append("Severity is the image-relative disease-pixel-proportion **proxy** "
             "(fraction of image pixels that are diseased). The **baseline** predicts "
             "the held-out crop's mean severity; it has R² = 0 by construction, so a "
             "model with R² < 0 is *worse than guessing that crop's average*. "
             "Every number is computed from `eval_test.json` `per_image`; each row is "
             "one experiment (one model + one augmentation rung), so folds are never "
             "pooled across rungs.\n")

    L.append("## Aggregate by experiment\n")
    L.append("| experiment | folds | fg Dice | fg IoU | MAE | R² | bias | R²<0 | worse than baseline |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for a in agg:
        L.append(f"| {a['label']} | {a['n_folds']} | "
                 f"{a['fg_dice']:.3f} ± {a['fg_dice_sd']:.3f} | "
                 f"{a['fg_iou']:.3f} ± {a['fg_iou_sd']:.3f} | "
                 f"{a['mae']:.3f} | {a['r2']:+.3f} ± {a['r2_sd']:.3f} | "
                 f"{a['bias']:+.3f} | {a['n_neg_r2']} | {a['n_worse']} |")
    L.append("")

    for a in agg:
        sub = sorted([r for r in rows if r["exp"] == a["exp"]], key=lambda r: r["r2"])
        L.append(f"## Per-crop — {a['label']}\n")
        L.append("| held-out crop | n | fg Dice | fg IoU | fg P | fg R | MAE | R² | bias | mean GT | mean pred | base MAE | vs baseline |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sub:
            verdict = "**worse**" if r["worse_than_baseline"] else "better"
            L.append(f"| {r['fold']} | {r['n']} | {r['fg_dice']:.3f} | {r['fg_iou']:.3f} | "
                     f"{r['fg_prec']:.3f} | {r['fg_rec']:.3f} | {r['mae']:.3f} | {r['r2']:+.3f} | "
                     f"{r['bias']:+.3f} | {r['mean_gt']:.3f} | {r['mean_pred']:.3f} | "
                     f"{r['base_mae']:.3f} | {verdict} |")
        L.append("")
    return "\n".join(L)


def figures(agg: list[dict], outdir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print(f"[skip figures] matplotlib unavailable: {e}")
        return
    outdir.mkdir(parents=True, exist_ok=True)

    points: dict[str, tuple[list, list]] = {}
    for run_id, d in iter_loco_evals():
        exp = run_id.split("_")[0]
        xs, ys = points.setdefault(exp, ([], []))
        xs += [p["gt_sev"] for p in d["per_image"]]
        ys += [p["pred_sev"] for p in d["per_image"]]

    exps = [a["exp"] for a in agg if a["exp"] in points]
    labels = {a["exp"]: a["label"] for a in agg}

    # 1. predicted vs actual severity, one panel per experiment
    #    Four square panels in a 2x2 grid (matching the thesis's other 2x2
    #    figure), sized close to the 150 mm display width so the titles and axis
    #    labels stay legible. A 1x4 row 18 in wide was scaled to ~32 %, shrinking
    #    10 pt text to ~3 pt.
    ncol = 2 if len(exps) > 1 else 1
    nrow = int(np.ceil(len(exps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.6, 3.3 * nrow), squeeze=False)
    for k, exp in enumerate(exps):
        ax = axes[k // ncol][k % ncol]
        xs, ys = np.array(points[exp][0]), np.array(points[exp][1])
        ax.scatter(xs, ys, s=5, alpha=0.25, edgecolors="none")
        hi = max(0.8, float(xs.max()))
        ax.plot([0, hi], [0, hi], "k--", lw=1)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("actual severity proxy", fontsize=11)
        ax.set_ylabel("predicted severity proxy", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.set_title(f"{labels[exp]}\nR²={_r2(xs, ys):+.3f}  MAE={np.mean(np.abs(ys - xs)):.3f}", fontsize=11)
    for k in range(len(exps), nrow * ncol):        # blank any unused cell
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"cross_crop_severity_scatter.{ext}", dpi=180)
    plt.close(fig)

    # 2. per-crop R2 bar chart, one series per experiment
    #    The thesis places figures at 150 mm (5.91 in), so a very wide, short
    #    canvas is scaled down hard: at 33 in wide the legend's 8 pt text became
    #    ~1.4 pt and vanished. Keeping the width near the display size and the
    #    type large makes it legible after the downscale.
    folds = sorted({d["split"]["fold"] for _, d in iter_loco_evals()})
    fig, ax = plt.subplots(figsize=(min(8.2, max(6.8, 0.28 * len(folds) * len(exps))), 5.2))
    width = 0.8 / len(exps)
    for i, exp in enumerate(exps):
        r2 = {}
        for run_id, d in iter_loco_evals():
            if run_id.split("_")[0] == exp:
                r2[d["split"]["fold"]] = d["metrics"]["r2"]
        ax.bar(np.arange(len(folds)) + i * width,
               [r2.get(f, np.nan) for f in folds], width, label=labels[exp])
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(np.arange(len(folds)) + 0.4 - width / 2)
    ax.set_xticklabels(folds, rotation=45, ha="right", fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("severity R²  (<0 = worse than crop-mean baseline)", fontsize=11)
    ax.legend(fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"cross_crop_r2_by_crop.{ext}", dpi=180)
    plt.close(fig)
    print(f"wrote figures to {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", default=DEFAULT_EXPS,
                    help="comma-separated experiment ids (default: the four thesis arms; "
                         "E10 is a from-scratch control and is passed explicitly)")
    ap.add_argument("--out", default="artifacts/analysis", help="output directory")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    exp_filter = set(args.exp.split(",")) if args.exp else None
    rows = load_folds(exp_filter)
    if not rows:
        raise SystemExit("no LOCO eval_test.json found -- has 09_evaluate.py been run?")
    agg = aggregate(rows)

    out = PROJECT_ROOT / args.out
    write_csv(out / "per_fold.csv", rows,
              ["exp", "model", "aug", "fold", "n", "fg_dice", "fg_iou", "fg_prec", "fg_rec",
               "mae", "r2", "bias", "mean_gt", "mean_pred", "over_frac",
               "base_mae", "d_mae", "worse_than_baseline"])
    write_csv(out / "aggregate.csv", agg,
              ["exp", "label", "n_folds", "fg_dice", "fg_dice_sd", "fg_iou", "fg_iou_sd",
               "mae", "mae_sd", "r2", "r2_sd", "bias", "n_neg_r2", "n_worse"])
    (out / "report.md").write_text(markdown_report(rows, agg), encoding="utf-8")
    print(f"wrote {out}/per_fold.csv, aggregate.csv, report.md  ({len(rows)} folds)")
    if not args.no_figures:
        figures(agg, PROJECT_ROOT / "docs" / "figures")


if __name__ == "__main__":
    main()
