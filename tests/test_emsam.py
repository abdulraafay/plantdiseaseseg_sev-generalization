"""EMSAM arm: contract, freezing, identity-at-init and overfit-one-batch proof.

Mirrors ``test_sam_lora.py``. The overfit test is the real proof that the arm
trains: the SAM encoder is frozen and only the MAA adapters + LFEM + FFM +
decoder learn, so a decreasing loss on a fixed batch shows the gradient path
through the adapted encoder actually works.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from plantseg_xfer.config import Config
from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.engine.train import train, train_step
from plantseg_xfer.losses import SegmentationLoss
from plantseg_xfer.models.emsam import (MAA, MSPM, EMSAMSegmenter,
                                        MAAWrappedBlock)
from plantseg_xfer.models.factory import (ARCHS, build_model,
                                          encoder_preprocessing, num_classes)

CLASSES = 59


def test_emsam_is_a_supported_arch():
    assert "emsam" in ARCHS


def test_forward_output_matches_input_resolution():
    """The engine contract: [2, 3, 128, 128] -> [2, 59, 128, 128] on CPU."""
    model = build_model("emsam", "vit_b", classes=CLASSES, encoder_weights=None)
    model.eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, CLASSES, 128, 128)
    assert num_classes(model) == CLASSES


def test_emsam_encoder_preprocessing_is_sam_statistics():
    mean, std = encoder_preprocessing("vit_b")
    assert mean == (0.485, 0.456, 0.406)
    assert std == (0.229, 0.224, 0.225)


def test_maa_is_identity_at_initialisation():
    """Zero-init up-projection: the adapter must not perturb SAM at step 0."""
    maa = MAA(dim=64, reduction=8).eval()
    x = torch.randn(2, 8, 8, 64)
    with torch.no_grad():
        assert torch.allclose(maa(x), x, atol=1e-6)


def test_mspm_preserves_shape_and_is_multi_scale():
    mspm = MSPM(dim=16)
    x = torch.randn(2, 16, 8, 8)
    with torch.no_grad():
        assert mspm(x).shape == x.shape


def test_emsam_freezes_sam_and_trains_only_adapters_and_head():
    model = build_model("emsam", "vit_b", classes=CLASSES, encoder_weights=None)

    # every ViT block was wrapped, with the requested number of adapters
    assert model.num_maa_blocks == len(model.encoder.blocks)
    assert all(isinstance(b, MAAWrappedBlock) for b in model.encoder.blocks)
    assert model.maa_per_block >= 1

    # the pretrained SAM weights are frozen ...
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "nothing is trainable"
    assert not any(n.startswith("encoder.") and ".adapters." not in n
                   for n in trainable)
    # ... and the adapter / fusion / head weights are the only trainable ones
    assert any(".adapters." in n for n in trainable)
    assert any(n.startswith("lfem.") for n in trainable)
    assert any(n.startswith("ffm.") for n in trainable)
    assert any(n.startswith("decoder.") for n in trainable)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train < 0.12 * n_total, (n_total, n_train)


def test_emsam_pretrained_weights_load():
    try:
        model = build_model("emsam", "vit_b", classes=CLASSES,
                            encoder_weights="imagenet")
    except Exception as exc:                              # noqa: BLE001 - offline CI
        pytest.skip(f"SAM pretrained checkpoint unavailable: {type(exc).__name__}: {exc}")

    random_model = build_model("emsam", "vit_b", classes=CLASSES,
                               encoder_weights=None)
    w_pretrained = model.encoder.patch_embed.proj.weight
    w_random = random_model.encoder.patch_embed.proj.weight
    assert w_pretrained.shape == w_random.shape
    assert not torch.allclose(w_pretrained, w_random)


def test_unknown_emsam_encoder_is_rejected():
    with pytest.raises(ValueError):
        build_model("emsam", "vit_h", classes=CLASSES, encoder_weights=None)


def test_overfit_one_batch_reduces_loss():
    """~50 steps on one synthetic batch must drive the loss down."""
    torch.manual_seed(0)
    device = "cpu"
    model = build_model("emsam", "vit_b", classes=2, encoder_weights=None).to(device)

    mask = torch.zeros(2, 128, 128, dtype=torch.long)
    mask[:, 32:96, 32:96] = 1
    images = torch.zeros(2, 3, 128, 128)
    images[:, :, 32:96, 32:96] = 1.0
    images += 0.1 * torch.randn_like(images)
    batch = {"image": images, "mask": mask}

    lut_t = torch.as_tensor(np.arange(256, dtype=np.uint8), dtype=torch.long)
    criterion = SegmentationLoss("ce")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    model.train()

    losses = [train_step(model, batch, lut_t, criterion, optimizer, None, device, False, 1.0)
              for _ in range(50)]
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])


def test_train_engine_runs_emsam_end_to_end(synth_dataset, tmp_path):
    """The unmodified training loop must drive ``arch: emsam`` end to end."""
    manifest = tmp_path / "manifest.csv"
    class_map = tmp_path / "class_map.json"
    build_manifest(synth_dataset, manifest, class_map, min_images=2)
    frame = load_manifest(manifest)

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    paths = frame["image_path"].tolist()
    cut = max(2, len(paths) - 3)
    (split_dir / "standard.json").write_text(json.dumps({
        "name": "standard", "fold": None,
        "train": paths[:cut], "val": paths[cut:], "test": [],
    }), encoding="utf-8")

    cfg = Config.from_dict({
        "run": {"id": "emsam_probe", "seed": 0, "device": "cpu"},
        "data": {"image_size": [64, 64], "num_workers": 0,
                 "split": {"name": "standard", "fold": None}},
        "model": {"arch": "emsam", "encoder": "vit_b",
                  "encoder_weights": None, "classes": "auto"},
        "loss": {"name": "ce", "class_weights": "none"},
        "optim": {"max_iters": 4, "batch_size": 2, "amp": False,
                  "log_every": 1, "eval_every": 2, "checkpoint_every": 2,
                  "sched": {"type": "poly", "power": 0.9, "warmup_iters": 0}},
        "eval": {"bootstrap_n": 0, "max_val_batches": 1},
    }).validate()

    out = tmp_path / "run"
    report = train(cfg, data_root=synth_dataset, manifest_path=manifest,
                   class_map_path=class_map, split_dir=split_dir, run_dir=out)

    assert (out / "metrics.json").exists()
    assert json.loads((out / "status.json").read_text(encoding="utf-8"))["state"] == "done"
    assert report["model"]["arch"] == "emsam"
    assert report["model"]["encoder"] == "vit_b"


def test_adapter_lr_multiplier_splits_param_groups():
    """``optim.adapter_lr_mult`` must raise only the MAA group, and survive the schedule."""
    from plantseg_xfer.config import Config
    from plantseg_xfer.engine.optim import IterScheduler, build_optimizer

    model = build_model("emsam", "vit_b", classes=5, encoder_weights=None)
    cfg = Config.from_dict({
        "optim": {"adapter_lr_mult": 10.0, "lr": 6e-5,
                  "sched": {"type": "poly", "power": 0.9, "warmup_iters": 0}},
    }).validate()
    opt = build_optimizer(cfg, model)

    assert len(opt.param_groups) == 2
    assert sorted(g["lr_mult"] for g in opt.param_groups) == [1.0, 10.0]

    sched = IterScheduler(opt, cfg.optim.sched, 100, cfg.optim.lr)
    sched.step(1)
    lrs = {g["lr_mult"]: g["lr"] for g in opt.param_groups}
    assert lrs[10.0] == pytest.approx(10.0 * lrs[1.0])

    # the boosted group really is the adapter set, not the head
    adapter_group = next(g for g in opt.param_groups if g["lr_mult"] == 10.0)
    head_group = next(g for g in opt.param_groups if g["lr_mult"] == 1.0)
    assert adapter_group["params"] and head_group["params"]
    assert sum(p.numel() for p in adapter_group["params"]) == sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and ".adapters." in n)


def test_adapter_lr_multiplier_defaults_to_single_group():
    from plantseg_xfer.config import Config
    from plantseg_xfer.engine.optim import build_optimizer

    model = build_model("emsam", "vit_b", classes=5, encoder_weights=None)
    cfg = Config.from_dict({"optim": {"lr": 6e-5}}).validate()
    opt = build_optimizer(cfg, model)
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0].get("lr_mult", 1.0) == 1.0


def test_emsam2_capacity_variant_forward_and_freezing():
    """The E13c variant: multi-scale decoder + wider adapters, encoder frozen."""
    model = build_model("emsam2", "vit_b", classes=CLASSES, encoder_weights=None)
    model.eval()
    with torch.no_grad():
        y = model(torch.randn(1, 3, 128, 128))
    assert y.shape == (1, CLASSES, 128, 128)
    assert num_classes(model) == CLASSES
    assert model.multi_scale_decoder is True

    # more trainable capacity than the base arm, but the SAM weights still frozen
    base = build_model("emsam", "vit_b", classes=CLASSES, encoder_weights=None)
    n2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n1 = sum(p.numel() for p in base.parameters() if p.requires_grad)
    assert n2 > n1
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert not any(n.startswith("encoder.") and ".adapters." not in n for n in trainable)
    assert any(".adapters." in n for n in trainable)
    assert any(n.startswith("up3.") for n in trainable)   # multi-scale decoder


def test_emsam_original_arch_is_unchanged():
    """Reproducibility: `emsam` must stay the single-scale architecture E13a/b ran."""
    model = build_model("emsam", "vit_b", classes=CLASSES, encoder_weights=None)
    assert model.multi_scale_decoder is False
    assert not hasattr(model, "up3")
