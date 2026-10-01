"""Iteration-based training engine.

* training is measured in **iterations**, not epochs, so every condition in the
  augmentation / transfer ladders can be compute-matched with ``max_iters``;
* the learning-rate schedule ends at ``max_iters`` by construction;
* the checkpoint used for reporting is selected on the **validation set drawn
  from the training domains only** -- never on the held-out crop;
* every run writes its resolved config, environment, per-eval history and final
  metrics to ``runs/<id>/`` so tables are generated from JSON, never by hand.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.classmap import load_class_map, remap_lut
from ..data.dataset import SegDataset
from ..data.manifest import load_manifest
from ..data.sampling import make_balanced_sampler, pixel_class_weights
from ..data.splits import load_split, slug
from ..data.transforms import SegTransform
from ..device import resolve_device, supports_amp
from ..logging_utils import get_logger
from ..losses import SegmentationLoss
from ..models.factory import build_model, encoder_preprocessing
from ..paths import PROJECT_ROOT, data_root as default_data_root, ensure_dir
from ..seeding import seed_everything, worker_init_fn
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluate import evaluate, summarize
from .optim import IterScheduler, build_optimizer

log = get_logger("plantseg_xfer.train")


def split_file(split_dir: str | Path, name: str, fold: str | None) -> Path:
    """Resolve the split file for a run.

    Fold names are *slugged* the same way the split writer slugs them, so both
    the canonical ``Apple::apple_black_rot`` and the already-slugged
    ``Apple_apple_black_rot`` resolve to the same file.
    """
    base = Path(split_dir)
    if name == "standard":
        return base / "standard.json"
    if name in ("loco", "oracle"):
        return base / name / f"fold_{slug(fold)}.json"
    if name == "leave_disease_out":
        return base / "leave_disease_out" / f"fold_{slug(fold)}.json"
    raise ValueError(f"unknown split name {name!r}")


def make_grad_scaler(use_amp: bool):
    if not use_amp:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except TypeError:                                    # older torch
        return torch.cuda.amp.GradScaler()


def train_step(model, batch, lut_t, criterion, optimizer, scaler, device,
               use_amp: bool, grad_clip: float) -> float:
    images = batch["image"].to(device, non_blocking=True)
    target = lut_t[batch["mask"].to(device)]
    optimizer.zero_grad(set_to_none=True)
    with (torch.amp.autocast("cuda", enabled=True) if use_amp else nullcontext()):
        loss = criterion(model(images), target)
    if scaler is not None:
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return float(loss.detach())


def run_id(cfg: Config) -> str:
    if cfg.run.id:
        return str(cfg.run.id)
    parts = [cfg.data.split.name]
    if cfg.data.split.fold:
        parts.append(str(cfg.data.split.fold).replace("::", "_"))
    parts += [cfg.model.arch, cfg.aug.rung, f"seed{cfg.run.seed}"]
    return "_".join(p.replace(" ", "") for p in parts)


def _write_status(out: Path, **payload) -> None:
    """Overwrite ``status.json`` -- the cloud runner reads this to skip finished runs."""
    (out / "status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train(cfg: Config, *, data_root=None, manifest_path=None, class_map_path=None,
          split_dir=None, run_dir=None, resume: bool = False) -> dict:
    device = resolve_device(cfg.run.device)
    use_amp = bool(cfg.optim.amp and supports_amp(device))
    seed_everything(cfg.run.seed)

    root = Path(data_root) if data_root else default_data_root()
    manifest_path = Path(manifest_path) if manifest_path else PROJECT_ROOT / cfg.data.manifest
    class_map_path = Path(class_map_path) if class_map_path else PROJECT_ROOT / cfg.data.class_map
    split_dir = Path(split_dir) if split_dir else PROJECT_ROOT / "artifacts" / "splits"

    frame = load_manifest(manifest_path)
    class_map = load_class_map(class_map_path)
    lut = remap_lut(class_map)
    num_classes = int(class_map["num_classes"])
    split = load_split(split_file(split_dir, cfg.data.split.name, cfg.data.split.fold))

    if not split["train"]:
        raise ValueError(f"split {cfg.data.split.name}/{cfg.data.split.fold} has no training images")

    mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
    train_ds = SegDataset(frame, root, paths=split["train"], seed=cfg.run.seed,
                          transform=SegTransform(cfg.aug.rung, cfg.data.image_size,
                                                 mean, std, train=True))
    val_ds = SegDataset(frame, root, paths=split["val"], seed=cfg.run.seed,
                        transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))

    sampler = (make_balanced_sampler(frame, num_classes, seed=cfg.run.seed)
               if cfg.data.sampler == "balanced" else None)
    workers = int(cfg.data.num_workers)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.optim.batch_size, shuffle=sampler is None, sampler=sampler,
        drop_last=len(train_ds) >= cfg.optim.batch_size, num_workers=workers,
        pin_memory=(device == "cuda"),
        worker_init_fn=worker_init_fn if workers > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=cfg.optim.batch_size, shuffle=False,
                            num_workers=workers)

    model = build_model(cfg.model.arch, cfg.model.encoder, num_classes,
                        cfg.model.encoder_weights).to(device)
    weight = (pixel_class_weights(frame, root, lut, num_classes,
                                  max_ratio=cfg.loss.class_weight_max_ratio)
              if cfg.loss.class_weights == "auto" else None)
    criterion = SegmentationLoss(cfg.loss.name, weight=weight,
                                 ignore_index=cfg.loss.ignore_index,
                                 dice_weight=cfg.loss.dice_weight).to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = IterScheduler(optimizer, cfg.optim.sched, cfg.optim.max_iters, cfg.optim.lr)
    scaler = make_grad_scaler(use_amp)
    lut_t = torch.as_tensor(lut, dtype=torch.long, device=device)

    rid = run_id(cfg)
    out = ensure_dir(Path(run_dir) if run_dir else PROJECT_ROOT / cfg.run.out_dir / rid)
    cfg.save(out / "config.resolved.yaml")
    config_yaml = (out / "config.resolved.yaml").read_text(encoding="utf-8")
    (out / "env.json").write_text(json.dumps({
        "device": device, "amp": use_amp, "torch": torch.__version__,
        "seed": cfg.run.seed, "run_id": rid,
        "n_train": len(train_ds), "n_val": len(val_ds), "num_classes": num_classes,
    }, indent=2) + "\n", encoding="utf-8")
    log.info("run %s | device=%s amp=%s | train=%d val=%d | classes=%d",
             rid, device, use_amp, len(train_ds), len(val_ds), num_classes)

    history_path = out / "history.jsonl"
    history: list[dict] = []
    best_score, best_iter = float("-inf"), 0
    iteration, started = 0, time.time()

    if resume:
        previous = (json.loads((out / "status.json").read_text(encoding="utf-8"))
                    if (out / "status.json").exists() else {})
        best_iter = int(previous.get("best_iteration", 0) or 0)
        if history_path.exists():
            history = [json.loads(line) for line in
                       history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if (out / "ckpt_last.pt").exists():
            info = load_checkpoint(out / "ckpt_last.pt", model=model, optimizer=optimizer,
                                   scaler=scaler, map_location=device)
            iteration = int(info["iteration"])
            if info["best_metric"] == info["best_metric"]:        # NaN means "never evaluated"
                best_score = float(info["best_metric"])
            log.info("resumed %s at iteration %d (best %.4f @%d, %d eval records)",
                     rid, iteration, best_score, best_iter, len(history))
        else:
            log.info("resume requested for %s but no ckpt_last.pt yet; starting fresh", rid)

    _write_status(out, run_id=rid, state="running", iteration=iteration,
                  max_iters=cfg.optim.max_iters, best_score=best_score,
                  best_iteration=best_iter, device=device, seconds=0.0)
    model.train()

    while iteration < cfg.optim.max_iters:
        for batch in train_loader:
            iteration += 1
            lr = scheduler.step(iteration)
            loss = train_step(model, batch, lut_t, criterion, optimizer, scaler,
                              device, use_amp, cfg.optim.grad_clip)
            if iteration % cfg.optim.log_every == 0 or iteration == 1:
                log.info("iter %d/%d | loss %.4f | lr %.2e | %.1fs",
                         iteration, cfg.optim.max_iters, loss, lr, time.time() - started)

            if iteration % cfg.optim.eval_every == 0 or iteration >= cfg.optim.max_iters:
                result = evaluate(model, val_loader, device, num_classes, lut,
                                  cfg.loss.ignore_index, cfg.eval.max_val_batches)
                metrics = summarize(result, bootstrap_n=0)
                score = float(metrics[cfg.eval.selection_metric])
                record = {
                    "iteration": iteration, "loss": loss, "lr": lr,
                    "selection_metric": cfg.eval.selection_metric, "score": score,
                    "foreground_dice": metrics["foreground_dice"], "miou": metrics["miou"],
                    "macc": metrics["macc"], "mae": metrics["mae"], "r2": metrics["r2"],
                }
                history.append(record)
                with history_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")
                log.info("eval @%d | %s %.4f | fg_dice %.4f | mIoU %.4f | MAE %.4f",
                         iteration, cfg.eval.selection_metric, score,
                         metrics["foreground_dice"], metrics["miou"], metrics["mae"])
                if score > best_score:
                    best_score, best_iter = score, iteration
                    # weights only: `best` exists for evaluation/export; only
                    # `ckpt_last` is ever resumed from, so storing optimiser
                    # state here would triple the size for nothing
                    # (measured: 102 MB vs 306 MB for DeepLabV3+/ResNet50).
                    save_checkpoint(out / "ckpt_best.pt", model=model,
                                    iteration=iteration, best_metric=best_score,
                                    config_yaml=config_yaml)
                _write_status(out, run_id=rid, state="running", iteration=iteration,
                              max_iters=cfg.optim.max_iters, best_score=best_score,
                              best_iteration=best_iter, device=device,
                              seconds=round(time.time() - started, 1))
                model.train()

            if iteration % cfg.optim.checkpoint_every == 0:
                save_checkpoint(out / "ckpt_last.pt", model=model, optimizer=optimizer,
                                scaler=scaler, iteration=iteration, best_metric=best_score,
                                config_yaml=config_yaml)
            if iteration >= cfg.optim.max_iters:
                break

    save_checkpoint(out / "ckpt_last.pt", model=model, optimizer=optimizer, scaler=scaler,
                    iteration=iteration, best_metric=best_score, config_yaml=config_yaml)
    final = summarize(evaluate(model, val_loader, device, num_classes, lut,
                               cfg.loss.ignore_index, cfg.eval.max_val_batches),
                      bootstrap_n=cfg.eval.bootstrap_n, seed=cfg.run.seed)

    report = {
        "run_id": rid, "device": device, "amp": use_amp, "seed": cfg.run.seed,
        "split": {"name": cfg.data.split.name, "fold": cfg.data.split.fold},
        "model": {"arch": cfg.model.arch, "encoder": cfg.model.encoder,
                  "encoder_weights": cfg.model.encoder_weights},
        "loss": cfg.loss.name, "aug_rung": cfg.aug.rung,
        "max_iters": cfg.optim.max_iters, "batch_size": cfg.optim.batch_size, "lr": cfg.optim.lr,
        "n_train": len(train_ds), "n_val": len(val_ds),
        "best": {"iteration": best_iter, "score": best_score,
                 "selection_metric": cfg.eval.selection_metric},
        "history": history, "final_val": final,
        "seconds": round(time.time() - started, 1), "out_dir": str(out),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_status(out, run_id=rid, state="done", iteration=iteration,
                  max_iters=cfg.optim.max_iters, best_score=best_score,
                  best_iteration=best_iter, device=device,
                  seconds=round(time.time() - started, 1),
                  selection_metric=cfg.eval.selection_metric,
                  final_val={k: final[k] for k in
                             ("n_images", "foreground_dice", "miou", "macc", "mae", "r2")})
    log.info("done %s | best %s %.4f @%d | %.1fs", rid, cfg.eval.selection_metric,
             best_score, best_iter, time.time() - started)
    return report
