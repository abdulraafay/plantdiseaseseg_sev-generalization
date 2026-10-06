"""Model construction on segmentation_models_pytorch (smp) + SAM/LoRA.

Every architecture returns an ``nn.Module`` whose ``forward`` maps a
``[B, 3, H, W]`` float tensor to ``[B, classes, H, W]`` logits, so the training
and evaluation loops are architecture-agnostic.
"""
from __future__ import annotations

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)
ARCHS = ("unet", "deeplabv3plus", "segformer", "upernet", "sam", "emsam", "emsam2")

# encoders handled outside smp (see models/sam_lora.py, models/emsam.py)
SAM_ENCODERS = ("vit_b",)


def build_model(arch: str, encoder: str, classes: int,
                encoder_weights: str | None = "imagenet"):
    """Create a segmentation model. ``classes`` must include background."""
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {ARCHS}, got {arch!r}")
    if classes < 2:
        raise ValueError(f"classes must be >= 2 (background + at least one disease), got {classes}")

    if arch == "sam":
        from .sam_lora import SAMLoRASegmenter

        return SAMLoRASegmenter(classes, encoder_name=encoder,
                                encoder_weights=encoder_weights)

    if arch == "emsam":
        from .emsam import EMSAMSegmenter

        return EMSAMSegmenter(classes, encoder_name=encoder,
                              encoder_weights=encoder_weights)

    if arch == "emsam2":
        from .emsam import EMSAMSegmenter

        # Capacity variant of the EMSAM arm: wider adapters (reduction 4), four
        # per block, and the multi-scale U-Net decoder that uses the LFEM's
        # 1/8, 1/4 and 1/2 stages as skips. E13a/E13b used the original
        # architecture, so `emsam` is left untouched for reproducibility.
        return EMSAMSegmenter(classes, encoder_name=encoder,
                              encoder_weights=encoder_weights,
                              maa_reduction=4, maa_per_block=4,
                              multi_scale_decoder=True)

    import segmentation_models_pytorch as smp

    return smp.create_model(arch, encoder_name=encoder,
                            encoder_weights=encoder_weights, classes=classes)


def encoder_preprocessing(encoder: str, weights: str = "imagenet") -> tuple[tuple, tuple]:
    """(mean, std) that the pretrained encoder expects.

    Taken from smp itself so the normalisation can never silently mismatch the
    pretrained weights; falls back to ImageNet statistics.

    SAM (``vit_b``) is not an smp encoder and is handled explicitly with SAM's
    own mean/std (which happen to equal the ImageNet statistics, since SAM was
    trained with them).
    """
    if encoder in SAM_ENCODERS:
        from .sam_lora import SAM_MEAN, SAM_STD

        return SAM_MEAN, SAM_STD

    try:
        import segmentation_models_pytorch as smp

        params = smp.encoders.get_preprocessing_params(encoder, weights)
        mean = tuple(float(v) for v in params["mean"])
        std = tuple(float(v) for v in params["std"])
        if len(mean) == 3 and len(std) == 3:
            return mean, std
    except Exception:                                     # pragma: no cover - fallback
        pass
    return DEFAULT_MEAN, DEFAULT_STD


def num_classes(model) -> int:
    """Out-channels of the final 1x1 conv."""
    import torch.nn as nn

    last = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last = module
    if last is None:
        raise ValueError("model has no Conv2d head")
    return int(last.out_channels)
