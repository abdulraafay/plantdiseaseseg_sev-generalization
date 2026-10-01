"""Training-engine tests: schedule, checkpoints, evaluation, overfit-one-batch."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from plantseg_xfer.config import Config, SchedCfg
from plantseg_xfer.engine.checkpoint import (load_checkpoint, save_checkpoint,
                                             state_dict_report)
from plantseg_xfer.engine.evaluate import evaluate, summarize
from plantseg_xfer.engine.optim import IterScheduler, build_optimizer, lr_factor
from plantseg_xfer.engine.train import train_step
from plantseg_xfer.losses import SegmentationLoss


# ---------------------------------------------------------------- schedule
def test_poly_schedule_spans_one_to_zero():
    sched = SchedCfg(type="poly", power=1.0, warmup_iters=0)
    assert lr_factor(0, 100, sched) == pytest.approx(1.0)
    assert lr_factor(50, 100, sched) == pytest.approx(0.5)
    assert lr_factor(100, 100, sched) == pytest.approx(0.0)


def test_warmup_ramps_up_then_decays():
    sched = SchedCfg(type="poly", power=1.0, warmup_iters=10)
    assert lr_factor(0, 100, sched) == pytest.approx(0.1)
    assert lr_factor(9, 100, sched) == pytest.approx(1.0)
    assert lr_factor(99, 100, sched) < 0.05


def test_cosine_schedule_reaches_zero():
    sched = SchedCfg(type="cosine", warmup_iters=0)
    assert lr_factor(0, 100, sched) == pytest.approx(1.0)
    assert lr_factor(100, 100, sched) == pytest.approx(0.0, abs=1e-9)


def test_scheduler_writes_learning_rate():
    cfg = Config()
    cfg.optim.lr = 0.1
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(cfg, model)
    scheduler = IterScheduler(optimizer, SchedCfg(type="poly", power=1.0, warmup_iters=0), 10, 0.1)
    scheduler.step(5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


# -------------------------------------------------------------- checkpoint
def test_checkpoint_roundtrip(tmp_path):
    model = torch.nn.Linear(4, 3)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model=model, iteration=7, best_metric=0.5, config_yaml="a: 1")
    clone = torch.nn.Linear(4, 3)
    info = load_checkpoint(path, model=clone)
    assert info["iteration"] == 7 and info["best_metric"] == pytest.approx(0.5)
    for a, b in zip(model.state_dict().values(), clone.state_dict().values()):
        assert torch.equal(a, b)


def test_state_dict_report_finds_mismatches():
    model = torch.nn.Linear(4, 3)
    report = state_dict_report(model, {"weight": torch.zeros(1), "extra": torch.zeros(1)})
    assert "bias" in report["missing"]
    assert "extra" in report["unexpected"]
    assert "weight" in report["shape_mismatch"]


# -------------------------------------------------------------- evaluation
class _ConstModel(torch.nn.Module):
    """Predicts class 1 everywhere -- a known-answer evaluation fixture."""

    def __init__(self, classes: int = 2):
        super().__init__()
        self.classes = classes

    def forward(self, x):
        out = torch.zeros(x.shape[0], self.classes, x.shape[2], x.shape[3])
        out[:, 1] = 1.0
        return out


class _FakeSegDataset(Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        raw = torch.zeros(8, 8, dtype=torch.long)
        raw[2:6, 2:6] = 1                                # 16 of 64 pixels are disease
        return {"image": torch.zeros(3, 8, 8), "mask": raw, "name": f"img{index}",
                "plant": "Crop", "disease": "d", "severity_gt": 0.25,
                "class_id": 1, "train_eligible": True, "dup_cluster_id": -1}


def test_evaluate_known_answer():
    lut = np.arange(256, dtype=np.uint8)
    loader = DataLoader(_FakeSegDataset(), batch_size=2)
    result = evaluate(_ConstModel(2), loader, "cpu", num_classes=2, lut=lut)
    metrics = summarize(result, bootstrap_n=0)
    assert metrics["n_images"] == 3
    # predicting disease everywhere: TP=16, FP=48 per image
    assert metrics["foreground_dice"] == pytest.approx(2 * 16 / (2 * 16 + 48))
    assert metrics["foreground_recall"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.75)


def test_summarize_keeps_per_class_and_per_group():
    """Per-class IoU and per-group severity must survive into the record.

    Both were computed and then discarded, which made per-disease analysis
    impossible without re-running inference.
    """
    lut = np.arange(256, dtype=np.uint8)
    loader = DataLoader(_FakeSegDataset(), batch_size=2)
    result = evaluate(_ConstModel(2), loader, "cpu", num_classes=2, lut=lut)
    metrics = summarize(result, bootstrap_n=0)

    # class 1 is predicted everywhere: tp=16, fp=48, fn=0 per image -> IoU 0.25
    assert metrics["per_class"]["iou"][1] == pytest.approx(16 / (16 + 48))
    # class 0 is present in the ground truth but never predicted -> IoU 0, not NaN
    assert metrics["per_class"]["iou"][0] == pytest.approx(0.0)
    # row sums are ground-truth pixel counts: 48 background + 16 disease per image
    assert metrics["per_class"]["pixels"] == pytest.approx([3 * 48, 3 * 16])

    crop = metrics["per_group"]["crop"]
    assert len(crop) == 1
    assert crop[0]["name"] == "Crop" and crop[0]["n"] == 3
    assert crop[0]["mae"] == pytest.approx(0.75)        # pred 1.0 vs gt 0.25
    assert crop[0]["mean_gt"] == pytest.approx(0.25)
    assert crop[0]["mae_norm"] == pytest.approx(3.0)    # raw MAE is not scale-free
    assert len(metrics["per_group"]["disease"]) == 1


def test_evaluate_restores_training_mode():
    model = _ConstModel(2)
    model.train()
    evaluate(model, DataLoader(_FakeSegDataset(), batch_size=2), "cpu", 2,
             np.arange(256, dtype=np.uint8))
    assert model.training


# -------------------------------------------------------- overfit one batch
class _TinySeg(torch.nn.Module):
    def __init__(self, classes: int = 2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, classes, 1))

    def forward(self, x):
        return self.net(x)


def test_overfit_one_batch_reduces_loss():
    torch.manual_seed(0)
    device = "cpu"
    model = _TinySeg(2).to(device)

    # a learnable task: bright region -> disease. Pure noise would be
    # impossible for a 3x3-receptive-field model, so it would prove nothing.
    mask = torch.zeros(2, 32, 32, dtype=torch.long)
    mask[:, 8:24, 8:24] = 1
    images = torch.zeros(2, 3, 32, 32)
    images[:, :, 8:24, 8:24] = 1.0
    images += 0.1 * torch.randn_like(images)
    batch = {"image": images, "mask": mask}

    lut = np.arange(256, dtype=np.uint8)
    lut_t = torch.as_tensor(lut, dtype=torch.long)
    criterion = SegmentationLoss("ce")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()

    losses = [train_step(model, batch, lut_t, criterion, optimizer, None, device, False, 1.0)
              for _ in range(60)]
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.5 * losses[0]
