"""The evaluation step must produce the held-out test numbers, and only ever read
the checkpoint that training already selected."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from plantseg_xfer.config import Config
from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.engine.train import train

import importlib.util


def _load_eval():
    path = Path(__file__).resolve().parents[1] / "scripts" / "09_evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load_eval()


def _fixture(synth_dataset, tmp_path):
    manifest = tmp_path / "manifest.csv"
    class_map = tmp_path / "class_map.json"
    build_manifest(synth_dataset, manifest, class_map, min_images=2)
    paths = load_manifest(manifest)["image_path"].tolist()
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    n = len(paths)
    (split_dir / "standard.json").write_text(json.dumps({
        "name": "standard", "fold": None,
        "train": paths[: n - 4], "val": paths[n - 4: n - 2], "test": paths[n - 2:],
    }), encoding="utf-8")
    return manifest, class_map, split_dir


def _config(max_iters: int = 2) -> Config:
    return Config.from_dict({
        "run": {"id": "eval_probe", "seed": 0, "device": "cpu"},
        "data": {"image_size": [64, 64], "num_workers": 0,
                 "split": {"name": "standard", "fold": None}},
        "model": {"arch": "unet", "encoder": "resnet34",
                  "encoder_weights": None, "classes": "auto"},
        "loss": {"name": "ce", "class_weights": "none"},
        "optim": {"max_iters": max_iters, "batch_size": 2, "amp": False,
                  "log_every": 1, "eval_every": 2, "checkpoint_every": 2,
                  "sched": {"type": "poly", "power": 0.9, "warmup_iters": 0}},
        "eval": {"bootstrap_n": 0, "max_val_batches": None},
    }).validate()


@pytest.fixture
def trained_run(synth_dataset, tmp_path):
    manifest, class_map, split_dir = _fixture(synth_dataset, tmp_path)
    out = tmp_path / "run"
    train(_config(), data_root=synth_dataset, manifest_path=manifest,
          class_map_path=class_map, split_dir=split_dir, run_dir=out)
    return out, manifest, class_map, split_dir, synth_dataset


def test_evaluate_run_writes_test_metrics(trained_run):
    out, manifest, class_map, split_dir, root = trained_run
    rec = ev.evaluate_run(out, which="test", device="cpu", bootstrap_n=0,
                          data_root=root, manifest_path=manifest,
                          class_map_path=class_map, split_dir=split_dir)
    assert rec["which"] == "test"
    assert rec["run_id"] == "eval_probe"
    assert rec["checkpoint_iteration"] > 0
    assert rec["metrics"]["n_images"] == 2          # the two test images
    for key in ("foreground_dice", "foreground_iou", "miou", "mae", "r2"):
        assert key in rec["metrics"]
    assert len(rec["per_image"]) == 2
    assert set(rec["per_image"][0]) == {"name", "plant", "disease", "gt_sev", "pred_sev"}
    # it is written next to the run, not somewhere else
    assert (out / "eval_test.json").exists()
    on_disk = json.loads((out / "eval_test.json").read_text(encoding="utf-8"))
    assert on_disk["metrics"]["n_images"] == 2


def test_evaluate_run_does_not_modify_the_checkpoint(trained_run):
    out, manifest, class_map, split_dir, root = trained_run
    before = (out / "ckpt_best.pt").stat().st_mtime_ns
    ev.evaluate_run(out, which="test", device="cpu", bootstrap_n=0,
                    data_root=root, manifest_path=manifest,
                    class_map_path=class_map, split_dir=split_dir)
    assert (out / "ckpt_best.pt").stat().st_mtime_ns == before


def test_evaluate_run_rejects_a_missing_checkpoint(trained_run):
    out, manifest, class_map, split_dir, root = trained_run
    (out / "ckpt_best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        ev.evaluate_run(out, which="test", device="cpu", bootstrap_n=0,
                        data_root=root, manifest_path=manifest,
                        class_map_path=class_map, split_dir=split_dir)


def test_summarise_all_pools_folds_per_experiment():
    def rec(run_id, fold, dice, mae):
        return {"run_id": run_id, "split": {"name": "loco", "fold": fold},
                "metrics": {"foreground_dice": dice, "foreground_iou": dice, "miou": 0.1,
                            "macc": 0.2, "mae": mae, "r2": 0.0}}
    table = ev.summarise_all([
        rec("E4_dlv3r50_loco-Apple_A2_T1_s0", "Apple", 0.60, 0.10),
        rec("E4_dlv3r50_loco-Corn_A2_T1_s0", "Corn", 0.40, 0.20),
        rec("E13_cnxtb_loco-Apple_A2_T1_s0", "Apple", 0.70, 0.05),
    ])
    assert set(table) == {"E4", "E13"}
    e4 = table["E4"]
    assert e4["n_folds"] == 2
    assert e4["foreground_dice"]["mean"] == pytest.approx(0.50)
    assert e4["foreground_dice"]["sd"] == pytest.approx(0.1414, abs=1e-3)
    # the worst fold is reported, not hidden by the mean
    assert e4["worst_fold"]["fold"] == "Corn"
    assert e4["worst_fold"]["foreground_dice"] == pytest.approx(0.40)
    assert table["E13"]["n_folds"] == 1
    assert table["E13"]["foreground_dice"]["sd"] == 0.0
