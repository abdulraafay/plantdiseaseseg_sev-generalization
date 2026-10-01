from __future__ import annotations

import pytest
import torch

from plantseg_xfer.losses import (IGNORE_INDEX, SegmentationLoss,
                                  class_weights_from_counts, soft_dice_loss)

ALL_LOSSES = ("ce", "weighted_ce", "focal", "dice", "ce_dice", "focal_dice")


def test_ignored_pixels_contribute_nothing():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 8, 8)
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[0, :4, :4] = 1
    target[0, 4:, :4] = IGNORE_INDEX

    crit = SegmentationLoss("ce", ignore_index=IGNORE_INDEX)
    baseline = crit(logits.clone(), target)

    perturbed = logits.clone()
    perturbed[0, :, 4:, :4] += 100.0                      # only ignored pixels
    assert torch.allclose(baseline, crit(perturbed, target))


def test_all_ignored_is_finite():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 4, 4)
    target = torch.full((1, 4, 4), IGNORE_INDEX, dtype=torch.long)
    for name in ALL_LOSSES:
        value = SegmentationLoss(name)(logits, target)
        assert torch.isfinite(value), name


def test_soft_dice_is_zero_for_a_perfect_prediction():
    logits = torch.full((1, 3, 4, 4), -10.0)
    logits[0, 1] = 10.0                                   # every pixel -> class 1
    target = torch.ones(1, 4, 4, dtype=torch.long)
    assert float(soft_dice_loss(logits, target)) < 1e-3


def test_class_weights_are_mean_one_over_present_classes():
    weights = class_weights_from_counts([100, 10, 10], 3)
    assert float(weights.mean()) == pytest.approx(1.0, abs=1e-6)
    assert float(weights[1]) > float(weights[0])          # rare classes weigh more


def test_class_weights_wrong_length_raises():
    with pytest.raises(ValueError):
        class_weights_from_counts([1, 2], 3)
