"""SAM ViT-B + LoRA arm: contract, freezing and overfit-one-batch proof.

The overfit test is the real proof that this arm trains: the encoder is a
frozen foundation model and only the LoRA adapters + the small decoder learn,
so a decreasing loss on a fixed batch demonstrates the gradient path through
the adapted encoder actually works.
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
from plantseg_xfer.models.factory import (ARCHS, build_model,
                                          encoder_preprocessing, num_classes)
from plantseg_xfer.models.sam_lora import LoRAQKV, SAM_MEAN, SAM_STD

CLASSES = 59


def test_sam_is_a_supported_arch():
    assert "sam" in ARCHS


def test_forward_output_matches_input_resolution():
    """DoD #2: [2, 3, 512, 512] -> [2, 59, 512, 512] on CPU."""
    model = build_model("sam", "vit_b", classes=CLASSES, encoder_weights=None)
    model.eval()
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, CLASSES, 512, 512)
    assert num_classes(model) == CLASSES


def test_sam_encoder_preprocessing_is_sam_statistics():
    mean, std = encoder_preprocessing("vit_b")
    assert mean == SAM_MEAN
    assert std == SAM_STD


def test_sam_lora_is_applied_and_base_is_frozen():
    """DoD #3: base SAM frozen; only LoRA + decoder trainable."""
    model = build_model("sam", "vit_b", classes=CLASSES, encoder_weights=None)

    # every attention block got an adapter
    assert model.num_lora_layers == len(model.encoder.blocks)
    assert all(isinstance(b.attn.qkv, LoRAQKV) for b in model.encoder.blocks)

    # the base encoder weights are frozen ...
    base_encoder = [p for n, p in model.encoder.named_parameters()
                    if not (n.startswith("blocks.") and ".qkv." in n)]
    assert base_encoder and all(not p.requires_grad for p in base_encoder)
    # ... and no frozen parameter leaked into the trainable set
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "nothing is trainable"
    assert not any(n.startswith("encoder.") and ".qkv." not in n for n in trainable)

    # LoRA adapters are trainable (4 matrices per attention block)
    lora_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and ".qkv." in n]
    assert len(lora_params) == 4 * len(model.encoder.blocks)
    # decoder is trainable
    assert any(n.startswith("decoder.") for n in trainable)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train < 0.02 * n_total, (n_total, n_train)


def test_sam_pretrained_weights_load():
    """DoD #1: ``build_model("sam", "vit_b", 59, "imagenet")`` constructs."""
    try:
        model = build_model("sam", "vit_b", classes=CLASSES, encoder_weights="imagenet")
    except Exception as exc:                              # noqa: BLE001 - offline CI
        pytest.skip(f"SAM pretrained checkpoint unavailable: {type(exc).__name__}: {exc}")

    # the loaded weights must differ from the random init
    random_model = build_model("sam", "vit_b", classes=CLASSES, encoder_weights=None)
    w_pretrained = model.encoder.patch_embed.proj.weight
    w_random = random_model.encoder.patch_embed.proj.weight
    assert w_pretrained.shape == w_random.shape
    assert not torch.allclose(w_pretrained, w_random)


def test_unknown_sam_encoder_is_rejected():
    with pytest.raises(ValueError):
        build_model("sam", "vit_h", classes=CLASSES, encoder_weights=None)


def test_overfit_one_batch_reduces_loss():
    """DoD #4: ~50 steps on one synthetic batch must drive the loss down."""
    torch.manual_seed(0)
    device = "cpu"
    model = build_model("sam", "vit_b", classes=2, encoder_weights=None).to(device)

    # a learnable task: bright region -> disease (same recipe as the generic
    # engine test, but at a size that keeps the CPU forward affordable)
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


def test_train_engine_runs_sam_end_to_end(synth_dataset, tmp_path):
    """The unmodified training loop must drive ``arch: sam`` end to end."""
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
        "run": {"id": "sam_probe", "seed": 0, "device": "cpu"},
        "data": {"image_size": [64, 64], "num_workers": 0,
                 "split": {"name": "standard", "fold": None}},
        "model": {"arch": "sam", "encoder": "vit_b",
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
    assert report["model"]["arch"] == "sam"
    assert report["model"]["encoder"] == "vit_b"
