"""Closed-set segmentation metrics from a confusion matrix.

Classes absent from the ground truth are reported as NaN and excluded from the
means (with the count reported), rather than silently scored as zero.
"""
from __future__ import annotations

import numpy as np


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    denom = tp + fp + fn
    return np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def dice_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def recall_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1).astype(np.float64)
    return np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)


def summarize_classes(cm: np.ndarray, include_background: bool = True) -> dict:
    """mIoU / mDice / mAcc (per-class recall) / aAcc, excluding absent classes."""
    cm = np.asarray(cm, dtype=np.int64)
    iou = iou_per_class(cm)
    dice = dice_per_class(cm)
    recall = recall_per_class(cm)

    # A class is "present" if it has ground-truth pixels. Using ~isnan(iou)
    # instead counts a class that is *predicted but absent from the ground
    # truth* as present with IoU 0, dragging the mean down -- wrong for open-set
    # (cross-crop) evaluation, where a held-out crop's classes never appear.
    present = cm.sum(axis=1) > 0
    selected = present.copy()
    if not include_background and selected.size:
        selected[0] = False
    if not selected.any():
        selected = present

    total = cm.sum()
    return {
        "miou": float(np.nanmean(iou[selected])) if selected.any() else float("nan"),
        "mdice": float(np.nanmean(dice[selected])) if selected.any() else float("nan"),
        "macc": float(np.nanmean(recall[selected])) if selected.any() else float("nan"),
        "aacc": float(np.diag(cm).sum() / total) if total else float("nan"),
        "n_classes_present": int(present.sum()),
        "per_class_iou": iou.tolist(),
        "per_class_dice": dice.tolist(),
        "per_class_recall": recall.tolist(),
        "class_pixels": cm.sum(axis=1).tolist(),
    }
