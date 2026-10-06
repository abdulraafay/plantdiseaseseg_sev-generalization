"""EMSAM: Enhanced Multi-Scale SAM, adapted to dense multi-class segmentation.

Reference
---------
Li, Feng, Zhang & Yang (2025), "EMSAM: enhanced multi-scale segment anything
model for leaf disease segmentation", *Frontiers in Plant Science* 16:1564079,
doi:10.3389/fpls.2025.1564079.

What is kept from the paper
---------------------------
EMSAM's three encoder-side ideas are implemented faithfully:

* **MAA** -- Multi-Scale Adaptive Adapter: a bottleneck adapter inserted into
  every SAM ViT block.  The pretrained block stays frozen; the adapter adds a
  depthwise-separable convolution plus a multi-scale pyramid (four pooled
  scales with content-dependent, sigmoid-gated weights) and a residual.  Two
  adapters per block, as in the paper.
* **LFEM** -- Local Feature Extraction Module: a CNN branch that reads the raw
  image and produces local/boundary features at the same 1/16 stride as SAM's
  neck, so the two branches can be fused.  Includes the paper's dilated-conv
  branch for a larger receptive field.
* **FFM** -- Feature Fusion Module: cross-branch attention with the query from
  the global (ViT) branch and the keys/values from the local (CNN) branch,
  followed by a squeeze-and-excitation channel gate and a residual.

What is deliberately *not* kept
-------------------------------
The paper's "Mask-Class Hybrid Decoder" extends SAM's *prompt* decoder to emit
one **binary** mask plus one **image-level** class label.  This study's contract
is different: a head must emit **per-pixel multi-class logits** ``[B, K, H, W]``
(58 diseases + background, background = 0) so the same training/evaluation
loops, grouped multi-class loss and mask-ratio severity proxy apply unchanged.
A prompt-based binary decoder cannot satisfy that contract -- there are no
prompts at training time, and it cannot say *which* disease a pixel carries.
The fused feature map is therefore decoded by a small conv head, exactly as the
SAM+LoRA arm (``models/sam_lora.py``) does; the "classification" signal is the
per-pixel class logits themselves.

Everything else (frozen SA-1B ViT-B image encoder, SAM mean/std, the
``[B, 3, H, W] -> [B, K, H, W]`` forward contract) mirrors ``sam_lora.py`` so
the training engine is architecture-agnostic.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# SAM normalises with the ImageNet statistics (identical to sam_lora.py).
SAM_MEAN = (0.485, 0.456, 0.406)
SAM_STD = (0.229, 0.224, 0.225)

SAM_ENCODERS = ("vit_b",)

# pooling scales of the multi-scale pyramid inside the MAA
MSPM_SCALES = (1, 2, 4, 8)


class MSPM(nn.Module):
    """Multi-Scale Pyramid Module (paper eqs. 3--7).

    Four global average pools at different output sizes produce coarse-to-fine
    summaries; a 1x1 conv per scale emits a sigmoid gate that lets each feature
    choose how much of each scale it wants (content-dependent weights, rather
    than a fixed blend).  The gates are applied, the maps are bilinearly
    upsampled back to the input grid, concatenated with a depthwise-separable
    detail branch, and mixed by a final 1x1 conv.
    """

    def __init__(self, dim: int, scales: tuple[int, ...] = MSPM_SCALES):
        super().__init__()
        self.scales = tuple(scales)
        self.gates = nn.ModuleList([nn.Conv2d(dim, dim, 1) for _ in self.scales])
        self.detail = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.GELU(),
        )
        self.fuse = nn.Conv2d(dim * (len(self.scales) + 1), dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # [B, C, h, w]
        h, w = x.shape[-2:]
        parts = []
        for scale, gate in zip(self.scales, self.gates):
            pooled = F.adaptive_avg_pool2d(x, scale)
            pooled = pooled * torch.sigmoid(gate(pooled))
            parts.append(F.interpolate(pooled, size=(h, w), mode="bilinear",
                                       align_corners=False))
        parts.append(self.detail(x))
        return self.fuse(torch.cat(parts, dim=1))


class MAA(nn.Module):
    """Multi-Scale Adaptive Adapter (paper eqs. 2, 8).

    A bottleneck (reduce -> MSPM -> restore) with a residual, so at
    initialisation the adapter is close to identity and training starts from
    the pretrained SAM features.  Operates on the ViT's NHWC token layout.
    """

    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, dim // reduction)
        self.down = nn.Conv2d(dim, hidden, 1)
        self.act = nn.ReLU(inplace=True)
        self.mspm = MSPM(hidden)
        self.up = nn.Conv2d(hidden, dim, 1)
        # Zero-init the up-projection so the adapter is an exact identity at
        # step 0: training starts from the untouched pretrained SAM features
        # (the same reason the LoRA arm zero-inits its B matrices).
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # [B, H, W, C]
        z = x.permute(0, 3, 1, 2)                            # [B, C, H, W]
        z = self.act(self.down(z))
        z = self.mspm(z)
        z = self.up(z)
        return x + z.permute(0, 2, 3, 1)


class MAAWrappedBlock(nn.Module):
    """A frozen SAM ViT block with one or more trainable MAAs after it."""

    def __init__(self, base: nn.Module, dim: int, reduction: int = 8,
                 per_block: int = 2):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.adapters = nn.ModuleList(
            [MAA(dim, reduction) for _ in range(int(per_block))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.base(x)
        for adapter in self.adapters:
            x = adapter(x)
        return x


def inject_maa(encoder: nn.Module, dim: int, reduction: int = 8,
               per_block: int = 2) -> int:
    """Wrap every ViT block with :class:`MAAWrappedBlock`; return the count."""
    count = 0
    for index, block in enumerate(encoder.blocks):
        if not isinstance(block, MAAWrappedBlock):
            encoder.blocks[index] = MAAWrappedBlock(block, dim, reduction, per_block)
            count += 1
    return count


class LFEM(nn.Module):
    """Local Feature Extraction Module (paper eqs. 12--14).

    A small CNN stem with four stride-2 stages (input -> 1/16), a dilated-conv
    branch for a larger receptive field, and a 1x1 projection to the channel
    width of SAM's neck so the two branches can be fused token-for-token.
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 256,
                 widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        stages = []
        c = in_ch
        for w in widths:
            stages.append(nn.Sequential(
                nn.Conv2d(c, w, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                nn.Conv2d(w, w, 3, padding=1, bias=False),
                nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            ))
            c = w
        self.stem = nn.Sequential(*stages)
        self.dilate = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(c), nn.ReLU(inplace=True),
        )
        self.proj = nn.Conv2d(c, out_ch, 1)

    def forward(self, x: torch.Tensor):
        """Return ``(stage_features, fused)``.

        ``stage_features`` are the four stride-2 stage outputs (1/2, 1/4, 1/8,
        1/16) so a multi-scale decoder can use them as U-Net-style skips;
        ``fused`` is the 1/16 map projected to the neck width for the FFM.
        """
        feats = []
        f = x
        for stage in self.stem:
            f = stage(f)
            feats.append(f)
        last = feats[-1]
        return feats, self.proj(last + self.dilate(last))


class UpBlock(nn.Module):
    """One decoder step: bilinear upsample, concat an LFEM skip, two 3x3 convs."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch), nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel gate over tokens (paper eqs. 18--19)."""

    def __init__(self, dim: int, ratio: int = 16):
        super().__init__()
        hidden = max(1, dim // ratio)
        self.fc = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, dim), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # [B, N, C]
        return x * self.fc(x.mean(dim=1)).unsqueeze(1)


class FFM(nn.Module):
    """Feature Fusion Module (paper eqs. 16--19).

    Cross-branch attention: ``query`` comes from the global ViT tokens, while
    ``key``/``value`` come from the local CNN tokens, so the global branch can
    pull in boundary detail.  An SE gate then re-weights channels and a
    residual keeps the global representation.
    """

    def __init__(self, dim: int, heads: int = 8, se_ratio: int = 16):
        super().__init__()
        self.norm_g = nn.LayerNorm(dim)
        self.norm_l = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.se = SEBlock(dim, se_ratio)
        self.proj = nn.Linear(dim, dim)

    def forward(self, global_tokens: torch.Tensor,
                local_tokens: torch.Tensor) -> torch.Tensor:
        local = self.norm_l(local_tokens)
        att, _ = self.attn(self.norm_g(global_tokens), local, local,
                           need_weights=False)
        return global_tokens + self.proj(self.se(att))


class EMSAMSegmenter(nn.Module):
    """SAM ViT-B (frozen, MAA-adapted) + LFEM + FFM + a dense conv head.

    ``forward`` maps ``[B, 3, H, W]`` float images to ``[B, classes, H, W]``
    logits at the input resolution, matching the smp models used elsewhere.
    """

    def __init__(self, classes: int, encoder_name: str = "vit_b",
                 encoder_weights: str | None = "imagenet", maa_reduction: int = 8,
                 maa_per_block: int = 2, attn_heads: int = 8,
                 decoder_channels: tuple[int, int] = (128, 64),
                 lfem_widths: tuple[int, ...] = (32, 64, 128, 256),
                 multi_scale_decoder: bool = False):
        super().__init__()
        if encoder_name not in SAM_ENCODERS:
            raise ValueError(
                f"emsam encoder must be one of {SAM_ENCODERS}, got {encoder_name!r}")

        import timm

        # non-null ``encoder_weights`` means "load the official SA-1B ViT-B
        # image encoder" (SAM has no ImageNet classification checkpoint).
        pretrained = bool(encoder_weights) and str(encoder_weights).lower() not in (
            "none", "null", "false")
        self.encoder = timm.create_model("samvit_base_patch16", pretrained=pretrained,
                                         num_classes=0)
        for param in self.encoder.parameters():
            param.requires_grad_(False)

        embed_dim = int(self.encoder.embed_dim)              # 768
        neck_dim = int(self.encoder.num_features)            # 256
        self.num_maa_blocks = inject_maa(self.encoder, embed_dim,
                                         reduction=maa_reduction, per_block=maa_per_block)
        self.maa_per_block = int(maa_per_block)

        self.lfem = LFEM(3, neck_dim, lfem_widths)
        self.ffm = FFM(neck_dim, attn_heads)
        self.multi_scale_decoder = bool(multi_scale_decoder)

        if self.multi_scale_decoder:
            # U-Net-style decoder: the fused 1/16 map is upsampled and fused
            # with the LFEM's 1/8, 1/4 and 1/2 stages, giving the class head the
            # multi-scale context the single-scale SAM neck lacks. The final 1x1
            # to `classes` stays the last Conv2d so factory.num_classes finds it.
            s1, s2, s3 = lfem_widths[0], lfem_widths[1], lfem_widths[2]
            self.up3 = UpBlock(neck_dim, s3, 128)
            self.up2 = UpBlock(128, s2, 64)
            self.up1 = UpBlock(64, s1, 32)
            self.decoder = nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, classes, 1),
            )
        else:
            c1, c2 = decoder_channels
            self.decoder = nn.Sequential(
                nn.Conv2d(neck_dim, c1, 3, padding=1, bias=False),
                nn.GroupNorm(8, c1), nn.GELU(),
                nn.Conv2d(c1, c2, 3, padding=1, bias=False),
                nn.GroupNorm(8, c2), nn.GELU(),
                nn.Conv2d(c2, classes, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        global_map = self.encoder.forward_features(x)        # [B, 256, H/16, W/16]
        b, c, gh, gw = global_map.shape

        stage_feats, local_map = self.lfem(x)
        if local_map.shape[-2:] != (gh, gw):
            local_map = F.interpolate(local_map, size=(gh, gw), mode="bilinear",
                                      align_corners=False)

        global_tokens = global_map.flatten(2).transpose(1, 2)   # [B, N, C]
        local_tokens = local_map.flatten(2).transpose(1, 2)
        fused = self.ffm(global_tokens, local_tokens)           # [B, N, C]

        feature = fused.transpose(1, 2).reshape(b, c, gh, gw)
        if self.multi_scale_decoder:
            d = self.up3(feature, stage_feats[2])               # -> 1/8
            d = self.up2(d, stage_feats[1])                     # -> 1/4
            d = self.up1(d, stage_feats[0])                     # -> 1/2
            if d.shape[-2:] != (h, w):
                d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
            return self.decoder(d)

        logits = self.decoder(feature)
        if logits.shape[-2:] != (h, w):
            logits = F.interpolate(logits, size=(h, w), mode="bilinear",
                                   align_corners=False)
        return logits
