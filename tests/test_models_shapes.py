from __future__ import annotations

import pytest
import torch

from plantseg_xfer.models.factory import (ARCHS, build_model,
                                          encoder_preprocessing, num_classes)

CASES = [("unet", "resnet34"), ("deeplabv3plus", "resnet50"),
         ("segformer", "mit_b2"), ("upernet", "tu-convnext_base")]


@pytest.mark.parametrize("arch,encoder", CASES)
def test_forward_output_matches_input_resolution(arch, encoder):
    model = build_model(arch, encoder, classes=5, encoder_weights=None)
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 5, 64, 64)
    assert num_classes(model) == 5


def test_unknown_arch_is_rejected():
    with pytest.raises(ValueError):
        build_model("nope", "resnet34", 5, None)


def test_too_few_classes_rejected():
    with pytest.raises(ValueError):
        build_model("unet", "resnet34", 1, None)


def test_encoder_preprocessing_is_imagenet_like():
    mean, std = encoder_preprocessing("resnet50")
    assert len(mean) == 3 and len(std) == 3
    assert all(0.0 < v < 1.0 for v in mean)
    assert all(0.0 < v < 1.0 for v in std)


def test_arch_list_is_the_supported_set():
    assert ARCHS == ("unet", "deeplabv3plus", "segformer", "upernet", "sam", "emsam", "emsam2")
