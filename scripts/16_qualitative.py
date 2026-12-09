#!/usr/bin/env python
"""Qualitative failure panel: input, ground truth, prediction, severity.

The examiner should be able to *see* what goes wrong, not just read an R2. This
renders the five cases the supervisor asked for:

  1. a good case                     -- works on both axes
  2. a moderate failure
  3. a severe failure
  4. a crop where severity works
  5. a crop where severity is unreliable (Wheat / Garlic)

Selection is data-driven: candidate images are ranked by the severity error
already recorded in each fold's ``eval_test.json``, then the model is run on the
chosen handful to obtain the predicted mask. That keeps inference to a few
images rather than the whole test set.

By default this uses the ConvNeXt-B LOCO arm (E6), because it covers the crops
whose severity R2 went negative on the primary backbone. It is the *strongest*
arm, so the failures shown are the conservative (milder) version.

    PLANTSEG_ROOT="/Users/.../data/plantseg" \
      uv run --with matplotlib python scripts/16_qualitative.py --exp E6

Outputs: docs/figures/qualitative_panel.{png,pdf} and
         artifacts/analysis/qualitative_examples.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from plantseg_xfer.config import load_config                      # noqa: E402
from plantseg_xfer.data.classmap import load_class_map            # noqa: E402
from plantseg_xfer.data.dataset import SegDataset                 # noqa: E402
from plantseg_xfer.data.manifest import load_manifest             # noqa: E402
from plantseg_xfer.data.splits import load_split                  # noqa: E402
from plantseg_xfer.data.transforms import SegTransform            # noqa: E402
from plantseg_xfer.device import resolve_device                   # noqa: E402
from plantseg_xfer.engine.checkpoint import load_checkpoint       # noqa: E402
from plantseg_xfer.engine.train import split_file                 # noqa: E402
from plantseg_xfer.models.factory import (build_model,            # noqa: E402
                                          encoder_preprocessing)
from plantseg_xfer.paths import data_root as default_data_root    # noqa: E402

GT_COLOUR = (40, 200, 40)      # ground truth disease
PRED_COLOUR = (220, 40, 40)    # predicted disease


def runs_for(exp: str, runs_dir: Path) -> list[Path]:
    out = []
    for d in sorted(runs_dir.glob(f"{exp}_*")):
        if (d / "ckpt_best.pt").exists() and (d / "eval_test.json").exists():
            out.append(d)
    return out


def fold_summary(run_dir: Path) -> dict:
    ev = json.load(open(run_dir / "eval_test.json", encoding="utf-8"))
    per = ev["per_image"]
    errs = [abs(p["pred_sev"] - p["gt_sev"]) for p in per]
    return dict(run_dir=run_dir, fold=ev["split"]["fold"], r2=ev["metrics"]["r2"],
                mae=ev["metrics"]["mae"], per_image=per, errs=errs)


# A handful of images have a near-total disease mask (gt_sev > 0.9 -- almost
# every pixel labelled diseased). Those are real but degenerate, and a failure
# on one is not representative, so the "severe" case is chosen from images whose
# ground-truth severity is in a normal range.
NORMAL_GT = (0.05, 0.85)


def _indices(fold: dict, band: tuple[float, float] | None = None) -> list[int]:
    lo, hi = band or (0.0, 1.0)
    return [i for i, p in enumerate(fold["per_image"]) if lo <= p["gt_sev"] <= hi]


def _ex(fold: dict, i: int) -> dict:
    p = fold["per_image"][i]
    return dict(fold=fold["fold"], run_dir=fold["run_dir"], name=p["name"],
                gt=p["gt_sev"], pred=p["pred_sev"], err=float(fold["errs"][i]), r2=fold["r2"])


def pick(fold: dict, mode: str, band: tuple[float, float] | None = None) -> dict:
    """Choose one image from a fold by where its severity error sits."""
    idx = _indices(fold, band) or list(range(len(fold["per_image"])))
    errs = np.asarray([fold["errs"][i] for i in idx], dtype=float)
    target = float(np.quantile(errs, {"low": 0.10, "median": 0.50, "high": 0.90}[mode]))
    return _ex(fold, idx[int(np.argmin(np.abs(errs - target)))])


def choose_examples(exp: str, runs_dir: Path) -> list[dict]:
    folds = [fold_summary(d) for d in runs_for(exp, runs_dir)]
    if not folds:
        raise SystemExit(f"no complete runs for {exp}")
    order = sorted(folds, key=lambda f: f["r2"])          # worst .. best R2
    best, works = order[-1], (order[-2] if len(order) > 1 else order[-1])

    # the crop the supervisor named, if the arm covers it
    named = [f for f in folds if f["fold"] in ("Wheat", "Garlic")]
    unreliable = min(named, key=lambda f: f["r2"]) if named else order[0]

    # moderate: the remaining crop whose R2 is closest to a mildly-failing 0.15
    used = {best["fold"], works["fold"], unreliable["fold"]}
    pool = [f for f in folds if f["fold"] not in used] or folds
    moderate = min(pool, key=lambda f: abs(f["r2"] - 0.15))

    # severe: the worst error with a non-degenerate ground truth, in another crop
    cands = [(f["errs"][i], f, i) for f in folds if f["fold"] != unreliable["fold"]
             for i in _indices(f, NORMAL_GT)]
    _, sf, si = max(cands, key=lambda t: t[0])

    return [
        dict(label="1. Good case", **pick(best, "low")),
        dict(label="2. Moderate failure", **pick(moderate, "median")),
        dict(label="3. Severe failure", **_ex(sf, si)),
        # a success on a *substantial* severity, so the small error means something
        dict(label="4. Severity works", **pick(works, "low", band=(0.20, 0.70))),
        dict(label="5. Severity unreliable", **pick(unreliable, "high", band=NORMAL_GT)),
    ]


def predict_mask(run_dir: Path, frame, root: Path, path: str, device: str):
    cfg = load_config(run_dir / "config.resolved.yaml")
    num_classes = int(load_class_map(PROJECT_ROOT / cfg.data.class_map)["num_classes"])
    mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
    ds = SegDataset(frame, root, paths=[path],
                    transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))
    batch = next(iter(DataLoader(ds, batch_size=1, num_workers=0)))
    model = build_model(cfg.model.arch, cfg.model.encoder, num_classes, None).to(device)
    load_checkpoint(run_dir / "ckpt_best.pt", model=model, map_location=device)
    model.eval()
    with torch.no_grad():
        pred = model(batch["image"].to(device)).argmax(1)[0].cpu().numpy()
    gt = batch["mask"][0].numpy()
    return pred, gt


def load_display(root: Path, frame, path: str, size=(512, 512)):
    row = frame[frame["image_path"] == path].iloc[0]
    img = Image.open(root / path).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
    msk = Image.open(root / str(row["mask_path"])).resize((size[1], size[0]), Image.NEAREST)
    return np.asarray(img), np.asarray(msk)


def overlay(img: np.ndarray, mask: np.ndarray, colour) -> np.ndarray:
    out = img.astype(np.float32)
    m = mask.astype(bool)
    out[m] = 0.45 * out[m] + 0.55 * np.asarray(colour, dtype=np.float32)
    return out.astype(np.uint8)


def fg_dice(a: np.ndarray, b: np.ndarray) -> float:
    A, B = a.astype(bool), b.astype(bool)
    s = A.sum() + B.sum()
    return float(2 * (A & B).sum() / s) if s else 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E6")
    ap.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(args.data_root) if args.data_root else default_data_root()
    runs_dir = Path(args.runs_dir)
    device = resolve_device(args.device or "auto")
    frame = load_manifest(PROJECT_ROOT / "artifacts" / "manifest.csv")

    examples = choose_examples(args.exp, runs_dir)
    print(f"device={device}  data_root={root}")
    print(f"{'case':<24}{'crop':<10}{'gt':>7}{'pred':>8}{'|err|':>8}{'fgDice':>8}")
    for ex in examples:
        pred, gt = predict_mask(ex["run_dir"], frame, root, _path_for(frame, ex), device)
        img, gtmask = load_display(root, frame, _path_for(frame, ex))
        ex["_img"], ex["_gt"], ex["_pred"] = img, gtmask, pred
        ex["fg_dice"] = fg_dice(pred != 0, gtmask != 0)
        print(f"{ex['label']:<24}{ex['fold']:<10}{ex['gt']:>7.3f}{ex['pred']:>8.3f}"
              f"{ex['err']:>8.3f}{ex['fg_dice']:>8.3f}")

    outdir = PROJECT_ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.8, 2.35 * len(examples)))
    for r, ex in enumerate(examples):
        panels = [("Input", ex["_img"]),
                  ("Ground truth", overlay(ex["_img"], ex["_gt"] != 0, GT_COLOUR)),
                  ("Prediction", overlay(ex["_img"], ex["_pred"] != 0, PRED_COLOUR))]
        for c, (title, im) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=12)
        axes[r, 0].set_ylabel(
            f"{ex['label']}\n{ex['fold']}\nsev {ex['gt']:.2f}→{ex['pred']:.2f}\n"
            f"fg Dice {ex['fg_dice']:.2f}\ncrop R² {ex['r2']:+.2f}",
            fontsize=10.5, rotation=0, ha="right", va="center", labelpad=62)
    fig.suptitle("Cross-crop qualitative examples (held-out crop, never seen in training)",
                 fontsize=13)
    fig.tight_layout(rect=(0.07, 0, 1, 0.98))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"qualitative_panel.{ext}", dpi=170)
    plt.close(fig)

    csv_path = PROJECT_ROOT / "artifacts" / "analysis" / "qualitative_examples.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "crop", "image", "gt_sev", "pred_sev", "abs_err", "fg_dice", "crop_r2"])
        for ex in examples:
            w.writerow([ex["label"], ex["fold"], ex["name"], f"{ex['gt']:.4f}",
                        f"{ex['pred']:.4f}", f"{ex['err']:.4f}", f"{ex['fg_dice']:.4f}",
                        f"{ex['r2']:.4f}"])
    print(f"\nwrote {outdir}/qualitative_panel.png and {csv_path}")


def _path_for(frame, ex) -> str:
    return frame[frame["name"] == ex["name"]].iloc[0]["image_path"]


if __name__ == "__main__":
    main()
