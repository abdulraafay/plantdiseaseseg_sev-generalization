"""The determinism contract.

One place that seeds everything, so a run is repeatable. A seed is logged with
every run; replicated experiments reuse the same seed list across conditions so
that comparisons are paired.
"""
from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> int:
    """Seed python, numpy and (if installed) torch/cuda. Returns the seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional until the training milestone
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def worker_init_fn(worker_id: int) -> None:
    """Seed a DataLoader worker deterministically (torch.initial_seed is set)."""
    try:
        import torch

        base = int(torch.initial_seed()) % (2**31)
    except ImportError:
        base = 0
    s = (base + worker_id) % (2**31)
    np.random.seed(s)
    random.seed(s)
