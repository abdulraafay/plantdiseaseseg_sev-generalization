"""Losses with explicit ``ignore_index`` handling.

Ignored pixels (the sentinel 255) contribute no gradient *and* no normalisation,
in every loss term -- including Dice, where they must be masked out explicitly
(``ignore_index`` is a cross-entropy-only argument).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255

CE_LOSSES = ("ce", "weighted_ce", "ce_dice")
FOCAL_LOSSES = ("focal", "focal_dice")
DICE_LOSSES = ("dice", "ce_dice", "focal_dice")


def class_weights_from_counts(counts, num_classes: int,
                              ignore_index: int = IGNORE_INDEX,
                              power: float = 1.0,
                              max_ratio: float | None = None) -> torch.Tensor:
    """Inverse-frequency class weights, mean 1 over present classes.

    ``max_ratio`` caps how much more a rare class may be worth than the most
    common one. Pure inverse frequency is dangerous here: with background at
    0.0022 against 1.017 for disease (a 465x ratio) the cheapest way for the
    model to lower the loss was to paint disease over the whole image, which
    produced 3.5x over-segmentation, pinned foreground Dice at ~0.43 and biased
    the severity proxy by +0.55. Capping keeps the rare-class emphasis without
    rewarding over-prediction.
    """
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if counts.numel() != num_classes:
        raise ValueError(f"expected {num_classes} counts, got {counts.numel()}")
    weights = torch.zeros(num_classes, dtype=torch.float32)
    present = counts > 0
    if present.any():
        inv = (counts[present].sum() / counts[present]).pow(power)
        if max_ratio is not None and max_ratio > 0:
            inv = inv.clamp(max=float(max_ratio) * float(inv.min()))
        weights[present] = (inv / inv.mean()).float()
    if 0 <= ignore_index < num_classes:
        weights[ignore_index] = 0.0
    return weights


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                   ignore_index: int = IGNORE_INDEX, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice over classes, ignoring sentinel pixels."""
    num_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1)
    valid = (target != ignore_index).unsqueeze(1)                 # [B,1,H,W]
    safe = torch.where(valid.squeeze(1), target, torch.zeros_like(target))
    onehot = F.one_hot(safe.clamp(0, num_classes - 1), num_classes)
    onehot = onehot.permute(0, 3, 1, 2).to(probs.dtype) * valid
    probs = probs * valid

    dims = (0, 2, 3)
    tp = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * tp + eps) / (denom + eps)
    present = onehot.sum(dims) > 0
    if not bool(present.any()):
        return logits.sum() * 0.0
    return 1.0 - dice[present].mean()


class SegmentationLoss(nn.Module):
    """Cross-entropy and/or focal and/or Dice, selected by ``name``.

    name in: ce | weighted_ce | focal | dice | ce_dice | focal_dice
    ``weight`` is used by the CE/focal terms when provided.
    """

    def __init__(self, name: str = "weighted_ce", weight: torch.Tensor | None = None,
                 ignore_index: int = IGNORE_INDEX, dice_weight: float = 0.0,
                 gamma: float = 2.0):
        super().__init__()
        known = set(CE_LOSSES) | set(FOCAL_LOSSES) | set(DICE_LOSSES)
        if name not in known:
            raise ValueError(f"unknown loss {name!r}; expected one of {sorted(known)}")
        self.name = name
        self.ignore_index = int(ignore_index)
        self.dice_weight = float(dice_weight)
        self.gamma = float(gamma)
        self.register_buffer("weight", weight.clone() if weight is not None else torch.empty(0))

    # -- terms -------------------------------------------------------------
    def _cross_entropy(self, logits, target):
        if not bool((target != self.ignore_index).any()):
            return logits.sum() * 0.0                       # 0/0 guard
        weight = self.weight if self.weight.numel() else None
        return F.cross_entropy(logits, target, weight=weight, ignore_index=self.ignore_index)

    def _focal(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        valid = target != self.ignore_index
        safe = torch.where(valid, target, torch.zeros_like(target))
        logpt = logp.gather(1, safe.unsqueeze(1)).squeeze(1)
        loss = -(1.0 - logpt.exp()).pow(self.gamma) * logpt
        if self.weight.numel():
            loss = loss * self.weight.gather(0, safe.flatten()).view_as(loss)
        if not bool(valid.any()):
            return logits.sum() * 0.0
        return loss[valid].mean()

    # -- forward -----------------------------------------------------------
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 4:                              # [B,1,H,W] -> [B,H,W]
            target = target.squeeze(1)
        total = None
        if self.name in CE_LOSSES:
            total = self._cross_entropy(logits, target)
        elif self.name in FOCAL_LOSSES:
            total = self._focal(logits, target)
        if self.name in DICE_LOSSES:
            dice = soft_dice_loss(logits, target, self.ignore_index)
            weight = self.dice_weight if self.dice_weight > 0 else 1.0
            total = dice if total is None else total + weight * dice
        elif self.dice_weight > 0:
            total = total + self.dice_weight * soft_dice_loss(logits, target, self.ignore_index)
        return total
