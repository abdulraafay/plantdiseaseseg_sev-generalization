"""Stochastic inference for uncertainty estimation (E12 / RQ4).

Training-free: it reads ``ckpt_best.pt`` and never changes a model state. Two
flavours:

* **MC-dropout** --- keep the Dropout layers active and run T forward passes.
  Only ``Dropout`` modules are switched to train mode; ``BatchNorm`` stays in
  eval so its running statistics are never updated.
* **deterministic** --- a single pass (the entropy / MSP baseline).

Per-image scores are aggregated from the per-pixel probability maps:
``mean_entropy`` (higher = more uncertain), ``mean_msp`` (lower = more
uncertain) and ``mean_variance`` (the across-pass epistemic variance).
"""
from __future__ import annotations

import torch


def enable_dropout(model) -> int:
    """Set every Dropout module to train mode; leave BatchNorm in eval.

    Returns how many dropout modules were switched on (a run with none cannot
    produce an MC-dropout signal, which is worth knowing before interpreting it).
    """
    n = 0
    for module in model.modules():
        if module.__class__.__name__.startswith("Dropout"):
            module.train()
            n += 1
    return n


def _entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = probs.clamp_min(eps)
    return -(p * p.log()).sum(1)                     # [B,H,W]


@torch.no_grad()
def stochastic_predict(model, loader, device: str, passes: int = 10,
                       dropout: bool = True, max_batches: int | None = None) -> list[dict]:
    """T forward passes; one row of per-image uncertainty scores per image.

    With ``passes == 1`` this is the deterministic entropy/MSP baseline and the
    variance is exactly zero.
    """
    was_training = model.training
    model.eval()
    if dropout and passes > 1:
        enable_dropout(model)

    rows: list[dict] = []
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images = batch["image"].to(device)
        raw = batch["mask"]

        total = None
        total_sq = None
        for _ in range(passes):
            probs = torch.softmax(model(images), dim=1)          # [B,C,H,W]
            total = probs if total is None else total + probs
            total_sq = probs * probs if total_sq is None else total_sq + probs * probs
        mean = total / passes
        var = (total_sq / passes - mean * mean).clamp_min(0).sum(1)   # [B,H,W]
        ent = _entropy(mean)                                          # [B,H,W]
        msp = mean.max(1).values                                      # [B,H,W]
        pred = mean.argmax(1)                                         # [B,H,W]

        for b in range(images.shape[0]):
            rows.append({
                "name": str(batch["name"][b]),
                "plant": str(batch["plant"][b]),
                "disease": str(batch["disease"][b]),
                "gt_sev": float((raw[b] != 0).float().mean()),
                "pred_sev": float((pred[b] != 0).float().mean()),
                "mean_entropy": float(ent[b].mean()),
                "mean_msp": float(msp[b].mean()),
                "mean_variance": float(var[b].mean()),
            })

    if was_training:
        model.train()
    return rows
