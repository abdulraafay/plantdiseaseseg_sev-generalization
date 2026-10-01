from __future__ import annotations

import numpy as np
import pytest

from plantseg_xfer.metrics.severity import severity_metrics


def test_severity_known_answers():
    pred = np.array([0.2, 0.4, 0.6])
    gt = np.array([0.1, 0.4, 0.8])
    out = severity_metrics(pred, gt)
    assert out["mae"] == pytest.approx((0.1 + 0.0 + 0.2) / 3)
    assert out["bias"] == pytest.approx((0.1 + 0.0 - 0.2) / 3)
    assert out["n_images"] == 3


def test_severity_perfect_prediction():
    values = np.array([0.1, 0.5, 0.9, 0.3])
    out = severity_metrics(values, values)
    assert out["mae"] == 0.0
    assert out["bias"] == 0.0
    assert out["r2"] == pytest.approx(1.0)


def test_severity_constant_gt_has_undefined_r2():
    out = severity_metrics(np.array([0.2, 0.3]), np.array([0.5, 0.5]))
    assert np.isnan(out["r2"])


def test_severity_respects_indices():
    pred = np.array([0.0, 0.0, 0.5])
    gt = np.array([0.0, 0.0, 0.5])
    out = severity_metrics(pred, gt, indices=np.array([2]))
    assert out["mae"] == 0.0 and out["n_images"] == 1


def test_severity_shape_mismatch_raises():
    with pytest.raises(ValueError):
        severity_metrics(np.array([0.1, 0.2]), np.array([0.1]))
