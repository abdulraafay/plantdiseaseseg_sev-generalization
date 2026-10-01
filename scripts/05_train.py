#!/usr/bin/env python
"""Train one experiment from a YAML config.

    uv run python scripts/05_train.py configs/smoke.yaml
    uv run python scripts/05_train.py configs/loco/deeplabv3plus_r50_A2.yaml --max-iters 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plantseg_xfer.config import load_config          # noqa: E402
from plantseg_xfer.engine.train import run_id, train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--device", default=None, help="override run.device")
    ap.add_argument("--max-iters", type=int, default=None, help="override optim.max_iters")
    ap.add_argument("--run-id", default=None, help="override run.id")
    ap.add_argument("--resume", action="store_true",
                    help="continue from runs/<id>/ckpt_last.pt if it exists")
    ap.add_argument("--out-dir", default=None,
                    help="write the run under this directory instead of run.out_dir "
                         "(use for smoke tests so real runs/ is never polluted)")
    ap.add_argument("--max-val-batches", type=int, default=None,
                    help="cap validation batches (smoke tests only)")
    ap.add_argument("--num-workers", type=int, default=None,
                    help="override data.num_workers (a throughput knob only: it "
                         "cannot change results, so it is safe to tune on the pod)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--split-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg.run.device = args.device
    if args.max_iters:
        cfg.optim.max_iters = args.max_iters
    if args.run_id:
        cfg.run.id = args.run_id
    if args.max_val_batches is not None:
        cfg.eval.max_val_batches = args.max_val_batches
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
    cfg.validate()

    run_dir = None
    if args.out_dir:
        run_dir = Path(args.out_dir) / run_id(cfg)

    report = train(cfg, data_root=args.data_root, manifest_path=args.manifest,
                   class_map_path=args.class_map, split_dir=args.split_dir,
                   run_dir=run_dir, resume=args.resume)
    print(json.dumps({k: report[k] for k in ("run_id", "device", "amp", "best", "seconds")},
                     indent=2))


if __name__ == "__main__":
    main()
