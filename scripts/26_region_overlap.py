#!/usr/bin/env python
"""Region-wise overlap: how well do predicted pixels actually overlap the truth?

Runs the trained model over each held-out disease's test images and records, per
image, *region* overlap statistics -- not just the pooled fold number:

  fg_dice, fg_iou        overlap ratio (Jaccard / F1)
  precision, recall      over- vs under-segmentation
  gt_px, pred_px         lesion and prediction size
  dice_eroded            Dice after eroding both masks by k px -> "bulk" agreement;
                         a big jump from fg_dice to dice_eroded means the error is
                         concentrated at the *boundary*, not the bulk.

Then it looks for patterns (overlap vs lesion size, severity, disease; boundary
vs bulk; over/under-segmentation) and writes a CSV + figures.

    uv run --with matplotlib python scripts/26_region_overlap.py --exp E8 --device cpu

Writes artifacts/analysis/region_overlap_per_image.csv and
       artifacts/analysis/region_overlap_summary.csv
       docs/figures/region_overlap_{distribution,patterns}.{png,pdf}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from plantseg_xfer.config import load_config                      # noqa: E402
from plantseg_xfer.data.classmap import load_class_map            # noqa: E402
from plantseg_xfer.data.dataset import SegDataset                 # noqa: E402
from plantseg_xfer.data.manifest import load_manifest             # noqa: E402
from plantseg_xfer.data.transforms import SegTransform            # noqa: E402
from plantseg_xfer.device import resolve_device                   # noqa: E402
from plantseg_xfer.engine.checkpoint import load_checkpoint       # noqa: E402
from plantseg_xfer.models.factory import (build_model,            # noqa: E402
                                          encoder_preprocessing)
from plantseg_xfer.paths import data_root as default_data_root    # noqa: E402


def dilate(m: np.ndarray, k: int = 2) -> np.ndarray:
    out = m.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def erode(m: np.ndarray, k: int = 3) -> np.ndarray:
    return ~dilate(~m, k)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def boundary_f1(A: np.ndarray, B: np.ndarray, k: int = 2, d: int = 2) -> float:
    """Boundary F1 (BF score): do the two region *edges* agree within d pixels?

    BF << Dice  -> the error is concentrated at the boundary (edges disagree while
                   the bulk matches).  BF ~= Dice -> the error is bulk/whole-region.
    """
    ab = A & ~erode(A, k)
    bb = B & ~erode(B, k)
    if ab.sum() == 0 and bb.sum() == 0:
        return 1.0
    if ab.sum() == 0 or bb.sum() == 0:
        return 0.0
    rec = float((ab & dilate(bb, d)).sum() / ab.sum())   # GT edge near predicted edge
    prec = float((bb & dilate(ab, d)).sum() / bb.sum())  # predicted edge near GT edge
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def rankdata(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a)); r[o] = np.arange(1, len(a) + 1)
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(rankdata(x[m]), rankdata(y[m]))[0, 1])


def config_for(run_dir: Path):
    """Prefer the run's resolved config; fall back to the generated one.

    The pod is gone and some later E8 runs were synced without
    ``config.resolved.yaml``; the generated config (configs/generated/<id>.yaml)
    resolves to the same architecture / size / class-map fields.
    """
    p = run_dir / "config.resolved.yaml"
    if p.exists():
        return load_config(p)
    return load_config(PROJECT_ROOT / "configs" / "generated" / f"{run_dir.name}.yaml")


def run_fold(run_dir: Path, frame, root: Path, device: str, max_per_fold: int = 0):
    cfg = config_for(run_dir)
    num_classes = int(load_class_map(PROJECT_ROOT / cfg.data.class_map)["num_classes"])
    mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
    ev = json.load(open(run_dir / "eval_test.json", encoding="utf-8"))
    fold = ev["split"]["fold"]
    names = [p["name"] for p in ev["per_image"]]
    sev = {p["name"]: (p["gt_sev"], p["pred_sev"]) for p in ev["per_image"]}
    paths = [frame[frame["name"] == n].iloc[0]["image_path"] for n in names]
    if max_per_fold and len(paths) > max_per_fold:
        keep = np.linspace(0, len(paths) - 1, max_per_fold).astype(int)
        names = [names[i] for i in keep]
        paths = [paths[i] for i in keep]

    model = build_model(cfg.model.arch, cfg.model.encoder, num_classes, None).to(device)
    load_checkpoint(run_dir / "ckpt_best.pt", model=model, map_location=device)
    model.eval()

    ds = SegDataset(frame, root, paths=paths,
                    transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))
    rows = []
    for i in range(len(ds)):
        item = ds[i]
        with torch.no_grad():
            pred = model(item["image"][None].to(device)).argmax(1)[0].cpu().numpy()
        gt = item["mask"].numpy()
        A, B = gt != 0, pred != 0
        inter = (A & B).sum(); union = (A | B).sum()
        g, p = int(A.sum()), int(B.sum())
        d = float(2 * inter / (g + p)) if (g + p) else 1.0
        iou = float(inter / union) if union else 1.0
        prec = float(inter / p) if p else 1.0
        rec = float(inter / g) if g else 1.0
        de = boundary_f1(A, B)
        gsev, psev = sev[names[i]]
        crop, _, disease = fold.partition("::")
        rows.append(dict(fold=fold, crop=crop, disease=disease or fold,
                         name=names[i], gt_sev=gsev, pred_sev=psev,
                         fg_dice=d, fg_iou=iou, precision=prec, recall=rec,
                         gt_px=g, pred_px=p, boundary_f1=de,
                         boundary_gap=de - d))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E8")
    ap.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--max-per-fold", type=int, default=0, help="subsample N images per fold (0=all)")
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_data_root()
    device = resolve_device(args.device)
    frame = load_manifest(PROJECT_ROOT / "artifacts" / "manifest.csv")
    runs = sorted(d for d in Path(args.runs_dir).glob(f"{args.exp}_*")
                  if (d / "ckpt_best.pt").exists() and (d / "eval_test.json").exists())
    if args.limit_folds:
        runs = runs[:args.limit_folds]
    print(f"device={device}  folds={len(runs)}  exp={args.exp}")

    allrows = []
    for j, d in enumerate(runs, 1):
        rows = run_fold(d, frame, root, device, args.max_per_fold)
        allrows += rows
        print(f"  [{j}/{len(runs)}] {d.name}  n={len(rows)}", flush=True)

    out = PROJECT_ROOT / "artifacts" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    per = out / f"region_overlap_per_image_{args.exp}.csv"
    with open(per, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        w.writeheader()
        for r in allrows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    d = np.array([r["fg_dice"] for r in allrows])
    iou = np.array([r["fg_iou"] for r in allrows])
    gap = np.array([r["boundary_gap"] for r in allrows])
    gpx = np.array([r["gt_px"] for r in allrows], float)
    sev = np.array([r["gt_sev"] for r in allrows])
    print(f"\nper-image fg Dice: mean {d.mean():.3f}  median {np.median(d):.3f}  "
          f"frac<0.5 {np.mean(d<0.5):.2f}  frac>0.8 {np.mean(d>0.8):.2f}")
    bf = np.array([r["boundary_f1"] for r in allrows])
    verdict = ("boundary-dominated" if gap.mean() < -0.15
               else "bulk / whole-region" if gap.mean() > -0.05 else "mixed")
    print(f"boundary vs bulk: mean Dice {d.mean():.3f}  boundary-F1 {bf.mean():.3f}  "
          f"gap {gap.mean():+.3f}  -> {verdict}")
    print(f"Spearman(Dice, gt_px)={spearman(d, gpx):+.3f}  "
          f"Spearman(Dice, severity)={spearman(d, sev):+.3f}  "
          f"Spearman(Dice, precision-recall)={spearman(d, [r['precision']-r['recall'] for r in allrows]):+.3f}")

    # per-disease summary
    from collections import defaultdict
    by = defaultdict(list)
    for r in allrows:
        by[r["fold"]].append(r)
    summ = []
    for f, rs in sorted(by.items()):
        dd = np.array([x["fg_dice"] for x in rs]); gg = np.array([x["boundary_gap"] for x in rs])
        crop, _, disease = f.partition("::")
        summ.append(dict(fold=f, crop=crop, disease=disease or f, n=len(rs),
                         fg_dice=float(dd.mean()), fg_dice_sd=float(dd.std()),
                         frac_below_0p5=float((dd < 0.5).mean()),
                         boundary_gap=float(gg.mean())))
    with open(out / f"region_overlap_summary_{args.exp}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {per} and {out / f'region_overlap_summary_{args.exp}.csv'}")

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[skip figures] {e}"); return
    figdir = PROJECT_ROOT / "docs" / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist(d, bins=40, color="#2F5C99", alpha=0.85)
    axes[0].set_xlabel("per-image fg Dice"); axes[0].set_ylabel("images")
    axes[0].set_title("Overlap distribution")
    axes[1].scatter(gpx, d, s=4, alpha=0.15, edgecolors="none")
    axes[1].set_xscale("log"); axes[1].set_xlabel("lesion size (GT pixels)")
    axes[1].set_ylabel("fg Dice"); axes[1].set_title(f"Overlap vs lesion size (ρ={spearman(d,gpx):+.2f})")
    axes[2].scatter(sev, d, s=4, alpha=0.15, edgecolors="none")
    axes[2].set_xlabel("severity proxy"); axes[2].set_ylabel("fg Dice")
    axes[2].set_title(f"Overlap vs severity (ρ={spearman(d,sev):+.2f})")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"region_overlap_distribution_{args.exp}.{ext}", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    o = sorted(summ, key=lambda r: r["fg_dice"])
    y = np.arange(len(o))
    ax.barh(y, [r["fg_dice"] for r in o], color="#2F5C99", height=0.8)
    ax.set_yticks(y); ax.set_yticklabels([f"{r['crop']} · {r['disease']}" for r in o], fontsize=6)
    ax.set_xlabel("mean per-image fg Dice"); ax.set_title("Region overlap by held-out disease")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"region_overlap_patterns_{args.exp}.{ext}", dpi=150)
    plt.close(fig)
    print(f"wrote figures to {figdir}")


if __name__ == "__main__":
    main()
