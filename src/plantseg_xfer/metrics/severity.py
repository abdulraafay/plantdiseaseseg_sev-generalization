"""Severity metrics.

Severity is an image-relative area proxy: ``S = (diseased pixels) / (image
pixels)``. The ground truth is the raw mask ratio; the prediction is the
fraction of pixels classified as any disease.
"""
from __future__ import annotations

import numpy as np


def severity_metrics(pred_fg: np.ndarray, gt_fg: np.ndarray, indices=None) -> dict:
    """MAE / R² / signed bias between per-image predicted and GT fractions."""
    pred = np.asarray(pred_fg, dtype=np.float64)
    gt = np.asarray(gt_fg, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    if indices is not None:
        idx = np.asarray(indices)
        pred, gt = pred[idx], gt[idx]
    if pred.size == 0:
        return {"mae": float("nan"), "r2": float("nan"), "bias": float("nan"), "n_images": 0}

    err = pred - gt
    ss_res = float((err ** 2).sum())
    ss_tot = float(((gt - gt.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "mae": float(np.abs(err).mean()),
        "r2": r2,
        "bias": float(err.mean()),
        "n_images": int(pred.size),
    }
