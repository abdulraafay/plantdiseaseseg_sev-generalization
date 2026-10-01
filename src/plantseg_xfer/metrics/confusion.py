"""Confusion accumulators.

Per-image sufficient statistics are stored, so bootstrap CIs and per-group
slicing are *exact* rather than approximate.
"""
from __future__ import annotations

import numpy as np

IGNORE_INDEX = 255


class ConfusionMatrix:
    """Closed-set confusion over class ids, ignoring the sentinel."""

    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self._mats: list[np.ndarray] = []

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred = np.asarray(pred).reshape(-1).astype(np.int64)
        target = np.asarray(target).reshape(-1).astype(np.int64)
        if pred.size and (pred.min() < 0 or pred.max() >= self.num_classes):
            raise ValueError("pred contains out-of-range class ids")
        valid = target != self.ignore_index
        if target[valid].size and target[valid].max() >= self.num_classes:
            raise ValueError("target contains out-of-range class ids")
        if valid.any():
            idx = target[valid] * self.num_classes + pred[valid]
            cm = np.bincount(idx, minlength=self.num_classes ** 2)
        else:
            cm = np.zeros(self.num_classes ** 2, dtype=np.int64)
        self._mats.append(cm.reshape(self.num_classes, self.num_classes).astype(np.int64))

    def matrices(self) -> np.ndarray:
        if not self._mats:
            return np.zeros((0, self.num_classes, self.num_classes), dtype=np.int64)
        return np.stack(self._mats)

    def aggregate(self, indices=None) -> np.ndarray:
        mats = self.matrices()
        if indices is not None:
            mats = mats[np.asarray(indices)]
        if len(mats) == 0:
            return np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        return mats.sum(axis=0)

    def __len__(self) -> int:
        return len(self._mats)


class BinaryConfusion:
    """Per-image TP/FP/FN/TN for the name-free foreground task.

    Uses the *raw* ground truth (any non-zero label is disease), so it works on
    held-out crops whose disease classes are not in the head.
    """

    def __init__(self):
        self._rows: list[list[int]] = []

    def update(self, pred_fg: np.ndarray, gt_fg: np.ndarray) -> None:
        pred = np.asarray(pred_fg).astype(bool).reshape(-1)
        gt = np.asarray(gt_fg).astype(bool).reshape(-1)
        tp = int(np.logical_and(pred, gt).sum())
        fp = int(np.logical_and(pred, ~gt).sum())
        fn = int(np.logical_and(~pred, gt).sum())
        tn = int(np.logical_and(~pred, ~gt).sum())
        self._rows.append([tp, fp, fn, tn])

    def counts(self) -> np.ndarray:
        if not self._rows:
            return np.zeros((0, 4), dtype=np.int64)
        return np.asarray(self._rows, dtype=np.int64)

    def metrics(self, indices=None) -> dict:
        counts = self.counts()
        if indices is not None:
            counts = counts[np.asarray(indices)]
        if len(counts) == 0:
            return {"foreground_iou": float("nan"), "foreground_dice": float("nan"),
                    "foreground_precision": float("nan"), "foreground_recall": float("nan"),
                    "n_images": 0}
        tp, fp, fn, _tn = (float(v) for v in counts.sum(axis=0))
        eps = 1e-9
        return {
            "foreground_iou": tp / (tp + fp + fn + eps),
            "foreground_dice": 2 * tp / (2 * tp + fp + fn + eps),
            "foreground_precision": tp / (tp + fp + eps),
            "foreground_recall": tp / (tp + fn + eps),
            "n_images": int(len(counts)),
        }

    def __len__(self) -> int:
        return len(self._rows)
