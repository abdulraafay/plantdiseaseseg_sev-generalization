#!/usr/bin/env python
"""In-domain oracle control, by re-scoring the in-domain checkpoint (no training).

The ``oracle`` split trains on *every* crop, so its train/val are identical to the
``standard`` split's; an oracle *training* run would therefore reproduce the
in-domain baseline exactly. This script gets the control for free instead: it
loads the in-domain checkpoint and scores it on each crop's oracle test set.

    uv run python scripts/12_oracle.py --run-dir runs/E2_dlv3r50_std_A2_T1_s0

Writes ``artifacts/oracle_control.json`` (per-crop metrics + per-image rows) and
prints the per-crop table. Evaluation only: it reads ``ckpt_best.pt`` and never
touches a model state.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# reuse the tested evaluator rather than duplicating its logic
_spec = importlib.util.spec_from_file_location("_evaluate", ROOT / "scripts" / "09_evaluate.py")
_ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ev)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="runs/E2_dlv3r50_std_A2_T1_s0",
                    help="the in-domain checkpoint to re-score (default: the DeepLabV3+ baseline E2)")
    ap.add_argument("--device", default=None, help="auto | cuda | mps | cpu")
    ap.add_argument("--out", default="artifacts/oracle_control.json")
    ap.add_argument("--save-folds", action="store_true",
                    help="also write per-fold records under artifacts/oracle_control/")
    args = ap.parse_args()

    split_dir = ROOT / "artifacts" / "splits" / "oracle"
    folds = sorted(p.stem[len("fold_"):] for p in split_dir.glob("fold_*.json"))
    if not folds:
        raise SystemExit(f"no oracle folds under {split_dir}; run `make splits` first")

    out = {
        "source_run": Path(args.run_dir).name,
        "which": "test",
        "note": "oracle control: the in-domain checkpoint re-scored on each crop's "
                "official test portion. No training -- oracle train/val == standard.",
        "folds": {},
    }

    print(f"re-scoring {args.run_dir} on {len(folds)} oracle folds\n")
    print(f"  {'crop':<10} {'n':>5} {'fgDice':>7} {'fgIoU':>7} {'MAE':>7} {'maeN':>6} "
          f"{'R2':>8} {'bias':>8}")
    print("  " + "-" * 62)
    for crop in folds:
        rec = _ev.evaluate_run(args.run_dir, which="test", device=args.device,
                               split_name="oracle", split_fold=crop, save=False)
        m = rec["metrics"]
        pg = m.get("per_group", {}).get("crop", [])
        out["folds"][crop] = {"metrics": m, "per_image": rec["per_image"],
                              "checkpoint": rec["checkpoint"],
                              "checkpoint_iteration": rec["checkpoint_iteration"]}
        if args.save_folds:
            p = ROOT / "artifacts" / "oracle_control" / f"fold_{crop}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"  {crop:<10} {m['n_images']:>5} {m['foreground_dice']:>7.4f} "
              f"{m['foreground_iou']:>7.4f} {m['mae']:>7.4f} "
              f"{(pg[0]['mae_norm'] if pg else float('nan')):>6.3f} "
              f"{m['r2']:>8.4f} {m['bias']:>+8.4f}")

    (ROOT / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
