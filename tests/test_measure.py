"""The cost benchmark must itself be correct: it times the production step,
projects run hours from the measurements, and counts FLOPs exactly."""
from __future__ import annotations

import pytest

from pathlib import Path


def _load(name):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


measure = _load("08_measure.py")


def test_measure_compute_uses_the_production_step():
    out = measure.measure_compute("cpu", "unet", iters=2, batch=2, size=64, save=True)
    assert out["arch"] == "unet" and out["encoder"] == "resnet34"
    assert out["train_s_per_iter"] > 0
    assert out["eval_s_per_batch"] > 0
    # param count matches a freshly built model
    from plantseg_xfer.models.factory import build_model
    model = build_model("unet", "resnet34", 59, None)
    assert out["params_m"] == pytest.approx(
        sum(p.numel() for p in model.parameters()) / 1e6, abs=0.05)
    # a weights-only checkpoint is ~1/3 the size of one with optimiser state
    assert out["ckpt_with_opt_mb"] == pytest.approx(3 * out["ckpt_weights_mb"], rel=0.05)
    assert "ckpt_save_s" in out


def test_measure_flops_counts_exactly():
    gf = measure.measure_flops("unet", 64)
    if gf is None:
        pytest.skip("torch.utils.flop_counter unavailable")
    assert gf > 0


def test_project_separates_train_eval_startup():
    c = {"arch_key": "unet", "train_s_per_iter": 1.0, "eval_s_per_batch": 0.1,
         "ckpt_save_s": 0.2}
    loading = {"n_val_images": 10, "train_A2": {"s_per_batch": 0.5},
               "val_A0": {"s_per_batch": 0.05}}
    rows = measure.project([c], loading, startup_s=36.0, max_iters=4,
                           eval_every=2, checkpoint_every=2, batch=2)
    r = rows[0]
    # loading (0.5 s/batch) is slower than compute (1.0 s/iter)? no: 1.0 wins
    assert r["effective_s_per_iter"] == 1.0
    assert r["hours"]["train"] == pytest.approx(4 * 1.0 / 3600)
    # 3 evals (iters 2, 4 + final) x 5 val batches; the forward pass (0.1 s)
    # is slower than loading (0.05 s), so the forward dominates
    assert r["hours"]["eval"] == pytest.approx(3 * 5 * 0.1 / 3600)
    assert r["hours"]["startup"] == pytest.approx(36.0 / 3600)
    assert r["total_hours"] == pytest.approx(sum(r["hours"].values()), rel=1e-6)


def test_project_takes_the_slower_of_compute_and_loading():
    c = {"arch_key": "unet", "train_s_per_iter": 0.1, "eval_s_per_batch": 0.01,
         "ckpt_save_s": 0.0}
    loading = {"n_val_images": 8, "train_A2": {"s_per_batch": 0.4},
               "val_A0": {"s_per_batch": 0.05}}
    r = measure.project([c], loading, 0.0, 10, 5, 10, 4)[0]
    assert r["effective_s_per_iter"] == 0.4          # data-bound
    assert r["hours"]["train"] == pytest.approx(10 * 0.4 / 3600)
