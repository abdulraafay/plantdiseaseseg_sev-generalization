"""Optimiser and iteration-based learning-rate schedule.

The schedule *ends at* ``optim.max_iters`` by construction: there is no separate
"end" value that can fall out of sync, which removes the classic
"learning-rate never anneals" bug entirely.
"""
from __future__ import annotations

import math

import torch


def build_optimizer(cfg, model) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    name = cfg.optim.name
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.optim.lr, momentum=0.9,
                               weight_decay=cfg.optim.weight_decay, nesterov=True)
    raise ValueError(f"unknown optimiser {name!r}")


def lr_factor(iteration: int, max_iters: int, sched) -> float:
    """Multiplier on the base learning rate at ``iteration`` (warmup, then decay)."""
    if max_iters <= 0:
        raise ValueError("max_iters must be > 0")
    warmup = max(0, int(sched.warmup_iters))
    if warmup > 0 and iteration < warmup:
        return float(iteration + 1) / float(warmup)
    span = max(1, max_iters - warmup)
    progress = min(max((iteration - warmup) / span, 0.0), 1.0)
    if sched.type == "poly":
        return (1.0 - progress) ** float(sched.power)
    if sched.type == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule {sched.type!r}")


class IterScheduler:
    """Sets ``lr = base_lr * lr_factor(iteration)`` on every step."""

    def __init__(self, optimizer, sched, max_iters: int, base_lr: float):
        self.optimizer = optimizer
        self.sched = sched
        self.max_iters = int(max_iters)
        self.base_lr = float(base_lr)
        self.last = float(base_lr)

    def step(self, iteration: int) -> float:
        lr = self.base_lr * lr_factor(iteration, self.max_iters, self.sched)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.last = lr
        return lr

    def get_last_lr(self) -> list[float]:
        return [g["lr"] for g in self.optimizer.param_groups]
