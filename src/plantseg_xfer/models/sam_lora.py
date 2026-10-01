"""SAM ViT-B image encoder adapted with LoRA, plus a small segmentation head.

Why ``timm`` (and not ``segment_anything`` / ``transformers``)
-------------------------------------------------------------
``timm`` is already an installed dependency (``segmentation-models-pytorch``
pulls it in), and its ``samvit_base_patch16`` is a faithful re-implementation
of SAM's ViT-B image encoder that loads Meta's official
``sam_vit_b_01ec64.pth`` checkpoint (``checkpoint_filter_fn`` strips the
``image_encoder.`` prefix).  This avoids adding either ``segment_anything`` or
``transformers`` as a new dependency.

The 512-vs-1024 positional-embedding problem is solved *inside* timm:
``VisionTransformerSAM.forward_features`` calls
``resample_abs_pos_embed_nhwc(self.pos_embed, x.shape[1:3])``, i.e. it
bilinearly resizes the learned absolute positional embedding from the native
64x64 patch grid to whatever grid the input produces (32x32 at 512px).  The
decomposed relative-position bias is likewise interpolated per input size by
``get_rel_pos``.  So we feed 512x512 directly and let timm adapt; no bespoke
interpolation code is needed and the pretrained weights are used unchanged.

LoRA is applied to the **Q and V** projections of every attention block.  timm
fuses Q/K/V into a single ``nn.Linear(dim, 3*dim)`` whose output is split into
three contiguous ``dim``-sized chunks (Q, K, V), so the adapters add a
low-rank delta to the Q and V chunks only, leaving K frozen.  The base encoder
is frozen end-to-end; only the LoRA matrices and the decoder head train.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# SAM normalises with the ImageNet statistics (the original SAM config uses
# pixel mean [123.675, 116.28, 103.53] / 255 == these values).
SAM_MEAN = (0.485, 0.456, 0.406)
SAM_STD = (0.229, 0.224, 0.225)

# encoder aliases accepted by this arm
SAM_ENCODERS = ("vit_b",)


class LoRAQKV(nn.Module):
    """Low-rank adapters on the Q and V slices of a fused QKV projection.

    ``base`` (the pretrained ``nn.Linear``) is frozen; only the four small
    adapter matrices train.  ``B`` is zero-initialised so the adapted layer is
    an exact identity at step 0 -- training starts from the pretrained SAM.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0):
        super().__init__()
        if base.out_features % 3 != 0:
            raise ValueError(
                f"LoRAQKV expects a fused QKV linear with 3*dim outputs, got {base.out_features}")
        self.base = base
        self.dim = base.out_features // 3
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.q_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.q_B = nn.Linear(self.rank, self.dim, bias=False)
        self.v_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.v_B = nn.Linear(self.rank, self.dim, bias=False)
        self.reset_parameters()

        for param in self.base.parameters():
            param.requires_grad_(False)

    def reset_parameters(self) -> None:
        for a, b in ((self.q_A, self.q_B), (self.v_A, self.v_B)):
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xd = self.drop(x)
        d = self.dim
        q = self.q_B(self.q_A(xd)) * self.scale
        v = self.v_B(self.v_A(xd)) * self.scale
        return torch.cat((out[..., :d] + q, out[..., d:2 * d], out[..., 2 * d:] + v), dim=-1)


def inject_lora(encoder: nn.Module, rank: int = 8, alpha: float = 16.0,
                dropout: float = 0.0) -> int:
    """Replace every ``attn.qkv`` with a :class:`LoRAQKV` wrapper; return the count."""
    count = 0
    for block in encoder.blocks:
        attn = block.attn
        if not isinstance(attn.qkv, LoRAQKV):
            attn.qkv = LoRAQKV(attn.qkv, rank=rank, alpha=alpha, dropout=dropout)
            count += 1
    return count


class SAMLoRASegmenter(nn.Module):
    """SAM ViT-B (frozen, LoRA-adapted) + a lightweight conv/upsample decoder.

    ``forward`` takes ``[B, 3, H, W]`` float images and returns
    ``[B, classes, H, W]`` logits at the input resolution, matching the
    contract of the smp models used by the rest of the codebase.
    """

    def __init__(self, classes: int, encoder_name: str = "vit_b",
                 encoder_weights: str | None = "imagenet", lora_rank: int = 8,
                 lora_alpha: float = 16.0, lora_dropout: float = 0.0,
                 decoder_channels: tuple[int, int] = (128, 64)):
        super().__init__()
        if encoder_name not in SAM_ENCODERS:
            raise ValueError(f"sam encoder must be one of {SAM_ENCODERS}, got {encoder_name!r}")

        import timm

        # SAM has no ImageNet-pretrained encoder: any non-null ``encoder_weights``
        # (the experiment plan uses "imagenet" for the T1 transfer rung) means
        # "load the official SA-1B ViT-B image encoder".  ``None`` -> random init.
        pretrained = bool(encoder_weights) and str(encoder_weights).lower() not in (
            "none", "null", "false")
        # num_classes=0 drops the classification head; we only use the image
        # encoder (patch embed -> blocks -> neck) via forward_features.
        self.encoder = timm.create_model("samvit_base_patch16", pretrained=pretrained,
                                         num_classes=0)
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.num_lora_layers = inject_lora(self.encoder, rank=lora_rank, alpha=lora_alpha,
                                           dropout=lora_dropout)

        feat = int(self.encoder.num_features)          # 256 (SAM neck output)
        c1, c2 = decoder_channels
        # Small head: two 3x3 convs on the 1/16 feature map, then a 1x1 to the
        # class logits, bilinearly upsampled to the input resolution. Kept
        # deliberately tiny -- this arm tests foundation-model transfer, not
        # decoder capacity.
        self.decoder = nn.Sequential(
            nn.Conv2d(feat, c1, 3, padding=1, bias=False),
            nn.GroupNorm(8, c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.GroupNorm(8, c2), nn.GELU(),
            nn.Conv2d(c2, classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        features = self.encoder.forward_features(x)    # [B, 256, H/16, W/16]
        logits = self.decoder(features)
        if logits.shape[-2:] != (h, w):
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits
