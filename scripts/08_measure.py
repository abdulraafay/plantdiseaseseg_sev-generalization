#!/usr/bin/env python
"""Measure what one training run actually costs on THIS machine.

    uv run python scripts/08_measure.py                      # all archs, real data
    uv run python scripts/08_measure.py --arch unet --iters 5
    uv run python scripts/08_measure.py --skip-loading       # synthetic batches only

The T4-hour numbers in `make plan` are *planning assumptions*, not measurements.
This script replaces them with measurements on the machine you are actually
using, and it measures the **production code path**: it calls the trainer's own
`train_step` (same autocast, same AMP scaler, same gradient clipping), loads
real images at the real resolution, and counts FLOPs with torch itself.

Run it on the pod right after `scripts/cloud/bootstrap.sh`, *before* committing
to a tier. `make report` later shows the actual hours of finished runs, so
estimate and reality can be compared directly.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch                                               # noqa: E402
from torch.utils.data import DataLoader                    # noqa: E402

from plantseg_xfer.data.classmap import load_class_map, remap_lut  # noqa: E402
from plantseg_xfer.data.dataset import SegDataset          # noqa: E402
from plantseg_xfer.data.manifest import load_manifest       # noqa: E402
from plantseg_xfer.data.sampling import pixel_class_weights  # noqa: E402
from plantseg_xfer.data.splits import load_split           # noqa: E402
from plantseg_xfer.data.transforms import SegTransform      # noqa: E402
from plantseg_xfer.device import resolve_device            # noqa: E402
from plantseg_xfer.engine.checkpoint import save_checkpoint  # noqa: E402
from plantseg_xfer.engine.train import make_grad_scaler, train_step  # noqa: E402
from plantseg_xfer.experiments import (BASE_ITERS, T4_PER_H100,  # noqa: E402
                                       USD_PER_H100_HOUR, plan, select)
from plantseg_xfer.losses import SegmentationLoss           # noqa: E402
from plantseg_xfer.models.factory import (build_model,     # noqa: E402
                                          encoder_preprocessing)
from plantseg_xfer.paths import PROJECT_ROOT, data_root as default_data_root  # noqa: E402
from plantseg_xfer.seeding import worker_init_fn           # noqa: E402

# short key -> (arch, encoder); mirrors experiments.ARCHS minus SAM (not built)
BENCH = {"unet": ("unet", "resnet34"),
         "dlv3": ("deeplabv3plus", "resnet50"),
         "segb2": ("segformer", "mit_b2"),
         # the PlantSeg paper's best architecture family (ConvNeXt-B, 40.69% mIoU).
         # Head held identical to the primary arm so the backbone is the only
         # variable; the UPerNet head variant cannot run on Apple MPS at all.
         "cnxt": ("deeplabv3plus", "tu-convnext_base"),
         # the two SAM-based arms (models/sam_lora.py, models/emsam.py)
         "samb": ("sam", "vit_b"),
         "emsam": ("emsam", "vit_b"),
         "emsam2": ("emsam2", "vit_b")}
NUM_CLASSES = 59


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def _default_loss_cfg():
    """The loss the generated configs actually train with.

    ``make measure`` decides whether a tier is affordable, so it must measure the
    real recipe. Hardcoding ``SegmentationLoss("ce")`` made it understate cost by
    ~40% the moment the recipe moved to ``ce_dice``.
    """
    from plantseg_xfer.config import load_config
    from plantseg_xfer.paths import PROJECT_ROOT

    sample = sorted((PROJECT_ROOT / "configs" / "generated").glob("*.yaml"))
    return load_config(sample[0]).loss if sample else None


def measure_compute(device: str, arch_key: str, iters: int, batch: int, size: int,
                    use_amp: bool = False, save: bool = False,
                    loss_cfg=None) -> dict:
    """Seconds per training iteration and per eval batch, via the production step."""
    arch, encoder = BENCH[arch_key]
    model = build_model(arch, encoder, NUM_CLASSES, None).to(device)
    params = sum(p.numel() for p in model.parameters())
    if loss_cfg is not None:
        criterion = SegmentationLoss(loss_cfg.name, dice_weight=loss_cfg.dice_weight)
    else:
        criterion = SegmentationLoss("ce")
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5)
    scaler = make_grad_scaler(use_amp)
    lut_t = torch.arange(256, dtype=torch.long, device=device)
    batch_data = {
        "image": torch.randn(batch, 3, size, size, device=device),
        "mask": torch.randint(1, NUM_CLASSES, (batch, size, size)),
    }

    model.train()
    for _ in range(3):
        train_step(model, batch_data, lut_t, criterion, optimizer, scaler,
                   device, use_amp, 1.0)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        train_step(model, batch_data, lut_t, criterion, optimizer, scaler,
                   device, use_amp, 1.0)
    sync(device)
    train_s = (time.perf_counter() - t0) / iters

    model.eval()
    images = batch_data["image"]
    eval_n = max(3, iters)
    with torch.no_grad():
        for _ in range(2):
            model(images)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(eval_n):
            model(images)
        sync(device)
        eval_s = (time.perf_counter() - t0) / eval_n

    out = {
        "arch_key": arch_key, "arch": arch, "encoder": encoder, "amp": use_amp,
        "params_m": round(params / 1e6, 1),
        "ckpt_weights_mb": round(params * 4 / 2**20, 1),
        "ckpt_with_opt_mb": round(params * 12 / 2**20, 1),
        "train_s_per_iter": round(train_s, 4),
        "eval_s_per_batch": round(eval_s, 4),
    }

    if save:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=True) as fh:
            t0 = time.perf_counter()
            save_checkpoint(fh.name, model=model, iteration=0, best_metric=0.0,
                            optimizer=optimizer)
            out["ckpt_save_s"] = round(time.perf_counter() - t0, 2)
    return out


def measure_flops(arch_key: str, size: int) -> float | None:
    """Forward-pass GFLOPs for ONE image (exact, counted by torch)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None
    arch, encoder = BENCH[arch_key]
    model = build_model(arch, encoder, NUM_CLASSES, None).eval()
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(torch.randn(1, 3, size, size))
    return counter.get_total_flops() / 1e9


def measure_loading(data_root, manifest, class_map, split_dir, num_workers,
                    batch: int, size: int, n_batches: int) -> dict:
    """How fast can this machine read + decode + resize + augment the images?

    The DataLoader prefetches (``prefetch_factor`` 2 per worker), so the first
    ``2 * num_workers`` batches arrive from a buffer and measure nothing. They
    are consumed as warm-up; only batches *after* the buffer is drained are
    timed.
    """
    df = load_manifest(manifest)
    lut = remap_lut(load_class_map(class_map))
    split = load_split(Path(split_dir) / "standard.json")
    mean, std = encoder_preprocessing("resnet50", "imagenet")
    root = Path(data_root)

    out: dict = {"n_train_images": len(split["train"]), "n_val_images": len(split["val"])}
    for key, paths, rung in (("train_A2", split["train"], "A2"),
                             ("val_A0", split["val"], "A0")):
        ds = SegDataset(df, root, paths=paths,
                        transform=SegTransform(rung, (size, size), mean, std, train=True))
        loader = DataLoader(ds, batch_size=batch, shuffle=False,
                            num_workers=num_workers,
                            worker_init_fn=worker_init_fn if num_workers else None)
        total_batches = len(loader)
        warmup = min(2 * num_workers + 8, max(1, total_batches - 1))
        timed = min(n_batches, total_batches - warmup)
        batches = iter(loader)
        for _ in range(warmup):
            next(batches)
        t0 = time.perf_counter()
        for _ in range(timed):
            next(batches)
        s_per_batch = (time.perf_counter() - t0) / timed
        out[key] = {"s_per_batch": round(s_per_batch, 4),
                    "ms_per_image": round(s_per_batch / batch * 1000, 1)}
    return out


def measure_startup(data_root, manifest, class_map) -> float:
    """One-time per-run cost: the per-pixel class weights read every training mask."""
    df = load_manifest(manifest)
    lut = remap_lut(load_class_map(class_map))
    t0 = time.perf_counter()
    pixel_class_weights(df, Path(data_root), lut, NUM_CLASSES)
    return round(time.perf_counter() - t0, 1)


def project(compute_rows: list[dict], loading: dict, startup_s: float,
            max_iters: int, eval_every: int, checkpoint_every: int,
            batch: int) -> list[dict]:
    """Full-run hours per architecture on THIS machine (train + eval + startup)."""
    val_batches = math.ceil(loading["n_val_images"] / batch)
    n_evals = max_iters // eval_every + 1
    rows = []
    for c in compute_rows:
        iter_s = max(c["train_s_per_iter"], loading["train_A2"]["s_per_batch"])
        save_s = c.get("ckpt_save_s", 1.0)
        hours = {
            "train": iter_s * max_iters / 3600,
            "eval": n_evals * val_batches
                    * max(c["eval_s_per_batch"], loading["val_A0"]["s_per_batch"]) / 3600,
            "startup": startup_s / 3600,
            "checkpoint": (max_iters // checkpoint_every + 2) * save_s / 3600,
        }
        rows.append({**c, "effective_s_per_iter": round(iter_s, 4),
                     "hours": hours,          # full precision; printing formats it
                     "total_hours": sum(hours.values())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--arch", default="all", choices=["all", *BENCH])
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                    help="train with autocast + GradScaler (default: on for CUDA, "
                         "matching the trainer)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--loading-batches", type=int, default=48)
    ap.add_argument("--max-iters", type=int, default=BASE_ITERS)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--usd-per-hour", type=float, default=None,
                    help="your GPU's hourly rate; prints a cost projection")
    ap.add_argument("--skip-loading", action="store_true")
    ap.add_argument("--skip-startup", action="store_true")
    ap.add_argument("--skip-flops", action="store_true")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--class-map", default=None)
    ap.add_argument("--split-dir", default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    use_amp = device.startswith("cuda") if args.amp is None else bool(args.amp)
    keys = list(BENCH) if args.arch == "all" else [args.arch]
    data_root = args.data_root or str(default_data_root())
    manifest = args.manifest or str(PROJECT_ROOT / "artifacts/manifest.csv")
    class_map = args.class_map or str(PROJECT_ROOT / "artifacts/class_map.json")
    split_dir = args.split_dir or str(PROJECT_ROOT / "artifacts/splits")

    print(f"device={device} torch={torch.__version__} "
          f"cuda_available={torch.cuda.is_available()} amp={use_amp}")
    print(f"measuring {keys} at {args.size}^2, batch {args.batch}, "
          f"{args.iters} timed iterations\n")

    if not args.skip_flops:
        print("-- forward-pass FLOPs (one image, counted by torch) --")
        for k in keys:
            gf = measure_flops(k, args.size)
            if gf is not None:
                # training does ~3x a forward pass (backward ~= 2x forward)
                print(f"  {k:<6} {gf:7.1f} GFLOPs/image -> "
                      f"{gf * 3 * args.batch / 1000:6.1f} TFLOPs per training iteration")
        print()

    loss_cfg = _default_loss_cfg()
    if loss_cfg is not None:
        print(f"-- loss: {loss_cfg.name} (dice_weight {loss_cfg.dice_weight}, "
              f"weight cap {loss_cfg.class_weight_max_ratio}) --")
    compute = [measure_compute(device, k, args.iters, args.batch, args.size,
                                use_amp=use_amp, save=True, loss_cfg=loss_cfg)
               for k in keys]
    print("-- measured compute (production train_step, steady state) --")
    for c in compute:
        print(f"  {c['arch_key']:<6} {c['arch']}/{c['encoder']:<10} "
              f"{c['params_m']:5.1f}M params | train {c['train_s_per_iter']:7.3f} s/iter | "
              f"eval {c['eval_s_per_batch']:6.3f} s/batch | "
              f"ckpt(best) {c['ckpt_weights_mb']:4.0f} MB, +(opt) {c['ckpt_with_opt_mb']:4.0f} MB | "
              f"save {c.get('ckpt_save_s')}s")
    print()

    if args.skip_loading:
        loading = {"n_val_images": 632, "train_A2": {"s_per_batch": 0.0},
                   "val_A0": {"s_per_batch": 0.0}}
    else:
        loading = measure_loading(data_root, manifest, class_map, split_dir,
                                   args.num_workers, args.batch, args.size,
                                   args.loading_batches)
        print(f"-- measured data loading ({args.num_workers} workers, "
              f"buffer drained) --")
        print(f"  train images={loading['n_train_images']}  "
              f"A2: {loading['train_A2']['ms_per_image']} ms/image "
              f"({loading['train_A2']['s_per_batch']} s/batch of {args.batch})")
        print(f"  val   images={loading['n_val_images']}  "
              f"A0: {loading['val_A0']['ms_per_image']} ms/image "
              f"({loading['val_A0']['s_per_batch']} s/batch)")
        print()

    startup = 0.0 if args.skip_startup else measure_startup(
        data_root, manifest, class_map)
    if not args.skip_startup:
        print(f"-- one-time startup per run: class weights = {startup} s --\n")

    rows = project(compute, loading, startup, args.max_iters, args.eval_every,
                   args.checkpoint_every, args.batch)
    print(f"-- projection: one full run ({args.max_iters} iters) on THIS machine --")
    for r in rows:
        h = r["hours"]
        print(f"  {r['arch_key']:<6} total {r['total_hours']:6.2f} h "
              f"(train {h['train']:6.2f} + eval {h['eval']:5.2f} "
              f"+ startup {h['startup']:.3f} + ckpt {h['checkpoint']:.3f}) | "
              f"effective {r['effective_s_per_iter']} s/iter")
    print()

    hours_by_arch = {r["arch_key"]: r["total_hours"] for r in rows}
    print("-- tier totals on THIS machine (ready runs only) --")
    runs = select(plan(), status="ready")
    for tier in ("core", "recommended", "full"):
        sel = select(runs, tier=tier)
        missing = sorted({r.arch_key for r in sel if r.arch_key not in hours_by_arch})
        total_h = sum(hours_by_arch.get(r.arch_key, 0.0) for r in sel)
        line = f"  {tier:<13} {len(sel):>4} runs  {total_h:8.1f} h"
        if args.usd_per_hour:
            line += f"  ~ USD {total_h * args.usd_per_hour:7.2f}"
        if missing:
            line += f"  (excludes unmeasured: {missing})"
        print(line)

    print(f"\nthe T4-hour model in `make plan` assumes {T4_PER_H100:g} T4-hours per "
          f"H100-hour at USD {USD_PER_H100_HOUR}/h. Those are assumptions; "
          f"the numbers above are measurements on this machine.")


if __name__ == "__main__":
    main()
