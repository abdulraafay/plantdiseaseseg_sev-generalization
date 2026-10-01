"""Bootstrap confidence intervals over images.

The unit of resampling is the *image*, because pixels within an image are
correlated. A closed-form proportion formula would overstate the evidence.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_ci(n_items: int, metric_fn: Callable[[np.ndarray], float],
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI for a metric defined on per-image statistics."""
    if n_items <= 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_boot": 0, "alpha": alpha}
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        values[b] = float(metric_fn(rng.integers(0, n_items, n_items)))
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "n_boot": int(n_boot), "alpha": float(alpha)}


def paired_bootstrap(n_items: int, metric_a: Callable[[np.ndarray], float],
                     metric_b: Callable[[np.ndarray], float],
                     n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired comparison of two methods on the *same* resampled images."""
    if n_items <= 0:
        return {"mean_diff": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "p_value": float("nan"), "n_boot": 0}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_items, n_items)
        diffs[b] = float(metric_a(idx)) - float(metric_b(idx))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return {"mean_diff": float(diffs.mean()), "lo": float(lo), "hi": float(hi),
            "p_value": float(min(1.0, p)), "n_boot": int(n_boot)}
