#!/usr/bin/env python
"""E9 --- uncertainty-based OOD detection and referral (RQ4).

Training-free. Loads a trained checkpoint, runs MC-dropout (or a single
deterministic pass) over

* the held-out crop's **test** images (out-of-domain), and
* the **training-domain validation** images (in-domain),

then reports, per uncertainty score:

* **AUROC** --- can it rank OOD above in-domain?
* a **referral curve** --- precision/recall of OOD detection at a referral budget;
* whether uncertainty **tracks severity error** on the OOD set.

    uv run python scripts/13_uncertainty.py --run-dir runs/E13_cnxtb_loco-Wheat_A2_T1_s0

Writes ``runs/<id>/uncertainty.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from torch.utils.data import DataLoader                       # noqa: E402

from plantseg_xfer.config import load_config                  # noqa: E402
from plantseg_xfer.data.classmap import load_class_map        # noqa: E402
from plantseg_xfer.data.dataset import SegDataset             # noqa: E402
from plantseg_xfer.data.manifest import load_manifest         # noqa: E402
from plantseg_xfer.data.splits import load_split              # noqa: E402
from plantseg_xfer.data.transforms import SegTransform        # noqa: E402
from plantseg_xfer.device import resolve_device               # noqa: E402
from plantseg_xfer.engine.checkpoint import load_checkpoint   # noqa: E402
from plantseg_xfer.engine.train import split_file             # noqa: E402
from plantseg_xfer.engine.uncertainty import stochastic_predict  # noqa: E402
from plantseg_xfer.metrics.uncertainty import (auroc, referral_curve,  # noqa: E402
                                               risk_coverage, spearman)
from plantseg_xfer.models.factory import build_model, encoder_preprocessing  # noqa: E402
from plantseg_xfer.paths import PROJECT_ROOT, data_root as default_data_root  # noqa: E402


def _loader(frame, root, paths, cfg, mean, std, num_workers):
    ds = SegDataset(frame, root, paths=paths, seed=cfg.run.seed,
                    transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))
    return DataLoader(ds, batch_size=cfg.optim.batch_size, shuffle=False, num_workers=num_workers)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--passes", type=int, default=10,
                    help="stochastic forward passes (1 = deterministic baseline)")
    ap.add_argument("--deterministic", action="store_true", help="single pass (entropy/MSP baseline)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-id-batches", type=int, default=None,
                    help="cap the in-domain (val) batches, e.g. to balance the AUROC classes")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-rows", action="store_true", help="also store per-image rows")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = load_config(run_dir / "config.resolved.yaml")
    dev = resolve_device(args.device or cfg.run.device)
    root = default_data_root()
    frame = load_manifest(PROJECT_ROOT / cfg.data.manifest)
    class_map = load_class_map(PROJECT_ROOT / cfg.data.class_map)
    num_classes = int(class_map["num_classes"])
    split = load_split(split_file(PROJECT_ROOT / "artifacts" / "splits",
                                  cfg.data.split.name, cfg.data.split.fold))
    if not split["test"] or not split["val"]:
        raise SystemExit(f"{cfg.run.id}: split {cfg.data.split.name}/{cfg.data.split.fold} "
                         f"needs both a test (OOD) and a val (in-domain) portion")

    mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
    ood_loader = _loader(frame, root, split["test"], cfg, mean, std, args.num_workers)
    id_loader = _loader(frame, root, split["val"], cfg, mean, std, args.num_workers)

    model = build_model(cfg.model.arch, cfg.model.encoder, num_classes, None).to(dev)
    load_checkpoint(run_dir / "ckpt_best.pt", model=model, map_location=dev)

    passes = 1 if args.deterministic else args.passes
    mode = "deterministic" if passes == 1 else "mc_dropout"
    print(f"{cfg.run.id}  [{cfg.data.split.name}/{cfg.data.split.fold}]  mode={mode} passes={passes}")

    ood = stochastic_predict(model, ood_loader, dev, passes=passes, dropout=(passes > 1))
    idr = stochastic_predict(model, id_loader, dev, passes=passes, dropout=(passes > 1),
                             max_batches=args.max_id_batches)

    scores = {
        "entropy":  [r["mean_entropy"] for r in ood] + [r["mean_entropy"] for r in idr],
        "neg_msp":  [-r["mean_msp"] for r in ood] + [-r["mean_msp"] for r in idr],
        "variance": [r["mean_variance"] for r in ood] + [r["mean_variance"] for r in idr],
    }
    labels = [True] * len(ood) + [False] * len(idr)

    err = [abs(r["pred_sev"] - r["gt_sev"]) for r in ood]
    ent = [r["mean_entropy"] for r in ood]

    out = {
        "run_id": cfg.run.id,
        "split": {"name": cfg.data.split.name, "fold": cfg.data.split.fold},
        "mode": mode, "passes": passes,
        "n_ood": len(ood), "n_id": len(idr),
        "auroc": {k: round(auroc(v, labels), 4) for k, v in scores.items()},
        "referral": {k: referral_curve(v, labels) for k, v in scores.items()},
        "severity_error": {
            "spearman_entropy_vs_abs_error": round(spearman(ent, err), 4),
            "risk_coverage_entropy": risk_coverage(ent, err),
        },
    }
    if args.save_rows:
        out["rows"] = {"ood": ood, "id": idr}

    target = Path(args.out) if args.out else run_dir / "uncertainty.json"
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"  OOD={len(ood)}  in-domain={len(idr)}")
    for k, v in out["auroc"].items():
        print(f"  AUROC {k:<10} {v:.3f}")
    print(f"  spearman(entropy, severity error) = "
          f"{out['severity_error']['spearman_entropy_vs_abs_error']:+.3f}")
    rc = out["referral"]["entropy"]
    print("  referral (entropy):  " + "  ".join(
        f"@{r['coverage']:.0%} P={r['precision']:.2f} R={r['recall']:.2f}" for r in rc))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
