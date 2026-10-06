from __future__ import annotations

import numpy as np
import pytest

from plantseg_xfer.losses import class_weights_from_counts
from plantseg_xfer.metrics.bootstrap import bootstrap_ci, paired_bootstrap
from plantseg_xfer.metrics.confusion import BinaryConfusion, ConfusionMatrix
from plantseg_xfer.metrics.segmentation import (dice_per_class, iou_per_class,
                                                summarize_classes)

# hand-computed 3-class confusion (rows = target, cols = prediction)
CM = np.array([
    [5, 0, 0],      # class 0: 5 pixels, all correct
    [1, 3, 0],      # class 1: 4 pixels, 3 correct
    [0, 1, 2],      # class 2: 3 pixels, 2 correct
], dtype=np.int64)


def test_iou_and_dice_known_answers():
    iou = iou_per_class(CM)
    dice = dice_per_class(CM)
    assert iou[0] == pytest.approx(5 / 6)
    assert iou[1] == pytest.approx(3 / 5)
    assert iou[2] == pytest.approx(2 / 3)
    assert dice[0] == pytest.approx(10 / 11)
    assert dice[1] == pytest.approx(6 / 8)
    assert dice[2] == pytest.approx(4 / 5)


def test_summarize_known_answers():
    out = summarize_classes(CM)
    assert out["miou"] == pytest.approx((5 / 6 + 3 / 5 + 2 / 3) / 3)
    assert out["mdice"] == pytest.approx((10 / 11 + 6 / 8 + 4 / 5) / 3)
    assert out["macc"] == pytest.approx((5 / 5 + 3 / 4 + 2 / 3) / 3)
    assert out["aacc"] == pytest.approx(10 / 12)
    assert out["n_classes_present"] == 3


def test_absent_classes_are_excluded_not_zeroed():
    cm = CM.copy()
    cm[2, :] = 0
    cm[:, 2] = 0                                   # class 2 never appears
    out = summarize_classes(cm)
    assert out["n_classes_present"] == 2
    assert out["miou"] == pytest.approx((5 / 6 + 3 / 4) / 2)


def test_predicted_but_absent_class_is_excluded_not_zeroed():
    """Regression: a class *predicted* but absent from the ground truth must be
    excluded, not counted as a zero. This is the open-set (cross-crop) case,
    where a held-out crop's classes never appear in the target."""
    cm = np.array([
        [5, 0, 1],      # class 2 is predicted once but is never a target
        [0, 4, 0],
        [0, 0, 0],
    ], dtype=np.int64)
    out = summarize_classes(cm)
    # class 0: tp=5, fp=0, fn=1 -> 5/6 ; class 1: 4/4 = 1.0 ; class 2 excluded
    assert out["n_classes_present"] == 2
    assert out["miou"] == pytest.approx((5 / 6 + 4 / 4) / 2)


def test_confusion_accumulator_ignores_sentinel():
    conf = ConfusionMatrix(num_classes=3)
    pred = np.array([[0, 1, 2, 0]])
    target = np.array([[0, 1, 255, 0]])
    conf.update(pred, target)
    cm = conf.aggregate()
    assert cm.sum() == 3                            # the ignored pixel is dropped
    assert cm[0, 0] == 2 and cm[1, 1] == 1


def test_binary_foreground_known_answer():
    conf = BinaryConfusion()
    conf.update(np.array([[1, 1], [0, 0]]), np.array([[1, 0], [1, 0]]))
    m = conf.metrics()
    # TP=1, FP=1, FN=1, TN=1
    assert m["foreground_iou"] == pytest.approx(1 / 3)
    assert m["foreground_dice"] == pytest.approx(1 / 2)
    assert m["foreground_precision"] == pytest.approx(1 / 2)
    assert m["foreground_recall"] == pytest.approx(1 / 2)


def test_bootstrap_ci_brackets_the_mean():
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    out = bootstrap_ci(len(values), lambda idx: float(values[idx].mean()),
                       n_boot=300, seed=0)
    assert out["lo"] <= out["mean"] <= out["hi"]
    assert out["lo"] < out["hi"]


def test_paired_bootstrap_identical_methods_is_not_significant():
    a = np.array([0.1, 0.2, 0.3, 0.4])
    out = paired_bootstrap(len(a), lambda i: float(a[i].mean()),
                           lambda i: float(a[i].mean()), n_boot=300, seed=0)
    assert abs(out["mean_diff"]) < 1e-12
    assert out["p_value"] > 0.9
