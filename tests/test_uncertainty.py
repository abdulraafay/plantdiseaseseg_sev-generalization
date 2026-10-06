"""Tests for the E12 uncertainty metrics and MC-dropout plumbing."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from plantseg_xfer.engine.uncertainty import enable_dropout
from plantseg_xfer.metrics.uncertainty import (auroc, referral_curve,
                                               risk_coverage, spearman)


def test_auroc_perfect_and_reversed():
    scores = [0.1, 0.2, 0.8, 0.9]
    assert auroc(scores, [False, False, True, True]) == pytest.approx(1.0)
    assert auroc(scores, [True, True, False, False]) == pytest.approx(0.0)


def test_auroc_ties_count_a_half():
    assert auroc([0.5, 0.5], [True, False]) == pytest.approx(0.5)


def test_auroc_needs_both_classes():
    assert np.isnan(auroc([0.1, 0.2], [True, True]))
    assert np.isnan(auroc([0.1, 0.2], [False, False]))


def test_referral_curve_catches_all_ood_when_separable():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    labels = [True, True, True, True, False, False, False, False, False, False]
    row = referral_curve(scores, labels, coverages=[0.4])[0]
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(1.0)


def test_risk_coverage_falls_when_uncertainty_tracks_error():
    scores = [i / 10 for i in range(10)]
    errors = [0.0] * 9 + [1.0]
    rc = risk_coverage(scores, errors, coverages=[0.0, 0.5])
    assert rc[1]["mae_kept"] < rc[0]["mae_kept"]


def test_spearman_monotonic_and_reversed():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_enable_dropout_leaves_batchnorm_in_eval():
    model = nn.Sequential(nn.Dropout(0.5), nn.BatchNorm2d(3), nn.Dropout(0.2))
    model.eval()
    n = enable_dropout(model)
    assert n == 2
    assert model[0].training and model[2].training
    assert not model[1].training          # BatchNorm must stay in eval


def test_stochastic_predict_is_deterministic_without_dropout():
    """passes=1 -> variance is exactly zero and entropy/MSP are well-formed."""
    from plantseg_xfer.engine.uncertainty import stochastic_predict

    class Toy(nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            logits = torch.zeros(b, 3, h, w)
            logits[:, 0] = 2.0                # confident background
            return logits

    class Loader:
        def __iter__(self):
            yield {"image": torch.zeros(2, 3, 8, 8), "mask": torch.zeros(2, 8, 8),
                   "name": ["a.jpg", "b.jpg"], "plant": ["Apple", "Apple"],
                   "disease": ["d", "d"]}

    rows = stochastic_predict(Toy(), Loader(), "cpu", passes=1, dropout=False)
    assert len(rows) == 2
    for r in rows:
        assert r["mean_variance"] == pytest.approx(0.0)
        assert 0.0 <= r["mean_msp"] <= 1.0
        assert r["mean_entropy"] >= 0.0
        assert r["gt_sev"] == pytest.approx(0.0)
