#!/usr/bin/env python
"""Evaluate trained runs on the held-out *test* set.

    uv run python scripts/09_evaluate.py --run-dir runs/E4_dlv3r50_loco-Apple_A2_T1_s0
    uv run python scripts/09_evaluate.py --all --which test
    uv run python scripts/09_evaluate.py --all --which val     # sanity: reproduces training's number

Why this exists as a separate step: training selects its checkpoint on the
*training-domain validation* set only (never the held-out domain). The test set
is therefore untouched until here. This script only *reads* ``ckpt_best.pt`` and
writes ``eval_<which>.json``; it can never influence which checkpoint is chosen.

``--all`` also pools the per-run numbers into the thesis table: mean +- SD across
folds per experiment, plus the worst fold.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch                                                # noqa: E402
from torch.utils.data import DataLoader                     # noqa: E402

from plantseg_xfer.config import load_config                # noqa: E402
from plantseg_xfer.data.classmap import load_class_map, remap_lut  # noqa: E402
from plantseg_xfer.data.dataset import SegDataset           # noqa: E402
from plantseg_xfer.data.manifest import load_manifest       # noqa: E402
from plantseg_xfer.data.splits import load_split            # noqa: E402
from plantseg_xfer.data.transforms import SegTransform      # noqa: E402
from plantseg_xfer.device import resolve_device             # noqa: E402
from plantseg_xfer.engine.checkpoint import load_checkpoint  # noqa: E402
from plantseg_xfer.engine.evaluate import evaluate, summarize  # noqa: E402
from plantseg_xfer.engine.train import split_file           # noqa: E402
from plantseg_xfer.experiments import plan, select          # noqa: E402
from plantseg_xfer.models.factory import (build_model,      # noqa: E402
                                          encoder_preprocessing)
from plantseg_xfer.paths import PROJECT_ROOT, data_root as default_data_root, runs_dir  # noqa: E402

# the numbers a thesis table needs
HEADLINE = ("n_images", "foreground_dice", "foreground_iou", "miou", "mdice",
            "macc", "aacc", "mae", "r2", "bias")


def evaluate_run(run_dir: str | Path, *, which: str = "test", device: str | None = None,
                 bootstrap_n: int | None = None, data_root=None, manifest_path=None,
                 class_map_path=None, split_dir=None, save: bool = True,
                 split_name: str | None = None, split_fold: str | None = None,
                 out_path: str | Path | None = None) -> dict:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.resolved.yaml")
    dev = resolve_device(device or cfg.run.device)

    root = Path(data_root) if data_root else default_data_root()
    manifest_path = Path(manifest_path) if manifest_path else PROJECT_ROOT / cfg.data.manifest
    class_map_path = Path(class_map_path) if class_map_path else PROJECT_ROOT / cfg.data.class_map
    split_dir = Path(split_dir) if split_dir else PROJECT_ROOT / "artifacts" / "splits"

    frame = load_manifest(manifest_path)
    class_map = load_class_map(class_map_path)
    lut = remap_lut(class_map)
    num_classes = int(class_map["num_classes"])
    split_name = split_name if split_name is not None else cfg.data.split.name
    split_fold = split_fold if split_fold is not None else cfg.data.split.fold
    split = load_split(split_file(split_dir, split_name, split_fold))

    paths = split[which]
    if not paths:
        raise ValueError(f"{cfg.run.id}: split {split_name}/{split_fold} "
                         f"has no {which} images")

    mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
    ds = SegDataset(frame, root, paths=paths, seed=cfg.run.seed,
                    transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))
    loader = DataLoader(ds, batch_size=cfg.optim.batch_size, shuffle=False,
                        num_workers=cfg.data.num_workers)

    model = build_model(cfg.model.arch, cfg.model.encoder, num_classes, None).to(dev)
    ckpt = run_dir / "ckpt_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{cfg.run.id}: no {ckpt.name} (run incomplete?)")
    info = load_checkpoint(ckpt, model=model, map_location=dev)

    result = evaluate(model, loader, dev, num_classes, lut, cfg.loss.ignore_index,
                      cfg.eval.max_val_batches)
    metrics = summarize(result,
                        bootstrap_n=cfg.eval.bootstrap_n if bootstrap_n is None else bootstrap_n,
                        seed=cfg.run.seed)

    # Per-class table: joins the confusion-derived IoU/Dice/recall with the class
    # identity and how much data that class actually had. This is what answers
    # "is this class hard because it is rare, or because it is intrinsically
    # hard?" -- and it needs no re-run of inference.
    #
    # NB: the confusion matrix is indexed by the *remapped* ``class_id`` (0..K,
    # background 0), not by the global ``index`` (0..114) that identifies the
    # disease in the raw dataset. Mixing the two silently reads the wrong row.
    by_path = dict(zip(frame["image_path"], frame["class_id"].astype(int)))

    def count_by_class(paths_) -> dict[int, int]:
        counts: dict[int, int] = {}
        for p in paths_:
            cid = by_path.get(p)
            if cid is not None and cid != 255:
                counts[cid] = counts.get(cid, 0) + 1
        return counts

    n_train = count_by_class(split["train"])
    n_eval = count_by_class(paths)
    pc = metrics["per_class"]
    per_class = [
        {
            "index": int(c["index"]),
            "class_id": int(c["class_id"]),
            "plant": c["plant"],
            "disease": c["disease"],
            "n_train": n_train.get(int(c["class_id"]), 0),
            "n_eval": n_eval.get(int(c["class_id"]), 0),
            "iou": pc["iou"][int(c["class_id"])],
            "dice": pc["dice"][int(c["class_id"])],
            "recall": pc["recall"][int(c["class_id"])],
            "pixels": pc["pixels"][int(c["class_id"])],
        }
        for c in class_map["classes"]
    ]

    record = {
        "run_id": cfg.run.id,
        "split": {"name": split_name, "fold": split_fold},
        "which": which,
        "model": {"arch": cfg.model.arch, "encoder": cfg.model.encoder},
        "checkpoint": ckpt.name,
        "checkpoint_iteration": info["iteration"],
        "device": dev,
        "metrics": metrics,
        "per_class": per_class,
        # per-image rows keep stratified analysis (by crop, disease, severity
        # decile) possible later without re-running inference
        "per_image": [
            {"name": n, "plant": p, "disease": d,
             "gt_sev": round(float(g), 6), "pred_sev": round(float(q), 6)}
            for n, p, d, g, q in zip(result.names, result.plants, result.diseases,
                                     result.gt_sev, result.pred_sev)
        ],
    }
    if save:
        target = Path(out_path) if out_path else run_dir / f"eval_{which}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def summarise_all(records: list[dict]) -> dict:
    """Pool per-run test metrics into per-experiment mean +- SD and the worst fold."""
    by_exp: dict[str, list[dict]] = {}
    for r in records:
        exp = r["run_id"].split("_")[0]
        by_exp.setdefault(exp, []).append(r)

    table = {}
    for exp, rows in sorted(by_exp.items()):
        entry: dict = {"n_folds": len(rows)}
        for key in ("foreground_dice", "foreground_iou", "miou", "macc", "mae", "r2"):
            vals = [r["metrics"][key] for r in rows if r["metrics"].get(key) is not None]
            if not vals:
                continue
            entry[key] = {
                "mean": round(statistics.fmean(vals), 4),
                "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }
        worst = min(rows, key=lambda r: r["metrics"]["foreground_dice"])
        entry["worst_fold"] = {"run_id": worst["run_id"],
                               "fold": worst["split"]["fold"],
                               "foreground_dice": round(worst["metrics"]["foreground_dice"], 4)}
        entry["folds"] = [r["split"]["fold"] for r in rows]
        table[exp] = entry
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=None, help="one run directory")
    ap.add_argument("--all", action="store_true", help="every run under runs/ with a checkpoint")
    ap.add_argument("--exp", default=None,
                    help="with --all, restrict to experiment id(s), e.g. E1,E2,E3")
    ap.add_argument("--which", default="test", choices=["test", "val", "train"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--bootstrap-n", type=int, default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--split-dir", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    root = Path(args.runs_dir) if args.runs_dir else runs_dir()
    common = dict(data_root=args.data_root, manifest_path=args.manifest,
                  class_map_path=args.class_map, split_dir=args.split_dir)

    if args.run_dir:
        rec = evaluate_run(args.run_dir, which=args.which, device=args.device,
                           bootstrap_n=args.bootstrap_n, **common)
        m = rec["metrics"]
        print(f"{rec['run_id']}  [{rec['split']['name']}/{rec['split']['fold']}] {args.which}")
        for k in HEADLINE:
            if k in m:
                print(f"   {k:16} {m[k] if isinstance(m[k], int) else round(m[k], 4)}")

        rows = [r for r in rec.get("per_class", []) if r["iou"] == r["iou"]]  # drop NaN
        if rows:
            print(f"\n   per-class ({len(rows)} present, worst IoU first)")
            print(f"   {'disease':<32}{'n_train':>8}{'n_eval':>7}{'IoU':>8}{'Dice':>8}{'recall':>8}")
            for r in sorted(rows, key=lambda r: r["iou"])[:12]:
                print(f"   {r['disease'][:31]:<32}{r['n_train']:>8}{r['n_eval']:>7}"
                      f"{r['iou']:>8.3f}{r['dice']:>8.3f}{r['recall']:>8.3f}")
            print(f"   ... ({len(rows) - 12} more)")
            print("\n   per-crop severity")
            print(f"   {'crop':<20}{'n':>5}{'MAE':>9}{'MAE/GT':>9}{'bias':>9}")
            for g in sorted(m["per_group"]["crop"], key=lambda g: -(g["mae_norm"] or 0))[:8]:
                print(f"   {g['name'][:19]:<20}{g['n']:>5}{g['mae']:>9.3f}"
                      f"{(g['mae_norm'] or 0):>9.2f}{g['bias']:>+9.3f}")
        return

    if not args.all:
        ap.error("pass --run-dir or --all")

    dirs = sorted(p.parent for p in root.glob("*/ckpt_best.pt"))
    if args.exp:
        # exact-id match, so --exp E1 cannot sweep in E10..E17
        wanted = {s.run_id for s in select(plan(), exp=args.exp)}
        dirs = [d for d in dirs if d.name in wanted]
    if not dirs:
        print(f"no runs with a checkpoint under {root}", file=sys.stderr)
        raise SystemExit(1)

    records, skipped = [], []
    for d in dirs:
        try:
            records.append(evaluate_run(d, which=args.which, device=args.device,
                                        bootstrap_n=args.bootstrap_n, **common))
        except Exception as exc:                              # keep going; report at the end
            skipped.append((d.name, f"{type(exc).__name__}: {exc}"))

    table = summarise_all(records)
    out = {"which": args.which, "n_runs": len(records), "n_skipped": len(skipped),
           "per_experiment": table, "skipped": skipped}
    (root / f"eval_summary_{args.which}.json").write_text(json.dumps(out, indent=2) + "\n",
                                                          encoding="utf-8")

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"{args.which}: {len(records)} runs evaluated, {len(skipped)} skipped")
    print(f"{'exp':<8}{'folds':>6}{'fg-Dice':>18}{'mIoU':>18}{'MAE':>18}  worst fold")
    print("-" * 96)
    for exp, e in table.items():
        def cell(k):
            v = e.get(k)
            return f"{v['mean']:.3f}±{v['sd']:.3f}" if v else "-"
        w = e["worst_fold"]
        print(f"{exp:<8}{e['n_folds']:>6}{cell('foreground_dice'):>18}"
              f"{cell('miou'):>18}{cell('mae'):>18}  {w['fold']} ({w['foreground_dice']:.3f})")
    print(f"\nwrote {root / f'eval_summary_{args.which}.json'}")
    for name, err in skipped:
        print(f"  skipped {name}: {err}")


if __name__ == "__main__":
    main()
