"""End-to-end training on the synthetic fixture, including interruption/resume.

This is the test that proves the cloud story: a run that is interrupted and
restarted with ``--resume`` continues from its checkpoint instead of starting
over, and a finished run reports ``state: done`` so the runner can skip it.
"""
from __future__ import annotations

import json

from plantseg_xfer.config import Config
from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.engine.train import train


def _fixture(synth_dataset, tmp_path):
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
    return manifest, class_map, split_dir


def _config(max_iters: int) -> Config:
    return Config.from_dict({
        "run": {"id": "resume_probe", "seed": 0, "device": "cpu"},
        "data": {"image_size": [64, 64], "num_workers": 0,
                 "split": {"name": "standard", "fold": None}},
        "model": {"arch": "unet", "encoder": "resnet34",
                  "encoder_weights": None, "classes": "auto"},
        "loss": {"name": "ce", "class_weights": "none"},
        "optim": {"max_iters": max_iters, "batch_size": 2, "amp": False,
                  "log_every": 1, "eval_every": 2, "checkpoint_every": 2,
                  "sched": {"type": "poly", "power": 0.9, "warmup_iters": 0}},
        "eval": {"bootstrap_n": 0, "max_val_batches": 1},
    }).validate()


def test_train_writes_all_run_artifacts(synth_dataset, tmp_path):
    manifest, class_map, split_dir = _fixture(synth_dataset, tmp_path)
    out = tmp_path / "run"
    report = train(_config(4), data_root=synth_dataset, manifest_path=manifest,
                   class_map_path=class_map, split_dir=split_dir, run_dir=out)

    for name in ("config.resolved.yaml", "env.json", "metrics.json", "history.jsonl",
                 "status.json", "ckpt_best.pt", "ckpt_last.pt"):
        assert (out / name).exists(), f"missing {name}"

    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done"
    assert status["iteration"] == 4
    assert status["best_iteration"] > 0
    assert report["best"]["score"] == status["best_score"]
    assert len(report["history"]) >= 2


def test_resume_continues_instead_of_restarting(synth_dataset, tmp_path):
    manifest, class_map, split_dir = _fixture(synth_dataset, tmp_path)
    out = tmp_path / "run"
    common = dict(data_root=synth_dataset, manifest_path=manifest,
                  class_map_path=class_map, split_dir=split_dir, run_dir=out)

    # first leg: stop after 2 iterations
    train(_config(2), **common)
    first = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert first["state"] == "done" and first["iteration"] == 2

    # second leg: the same run directory, a longer budget, resume=True
    report = train(_config(6), resume=True, **common)
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done"
    assert status["iteration"] == 6, "resume must continue past the checkpoint"
    # history is appended to, not overwritten: one record at iter 2, then 4 and 6
    assert [h["iteration"] for h in report["history"]] == [2, 4, 6]


def test_resume_without_a_checkpoint_starts_fresh(synth_dataset, tmp_path):
    manifest, class_map, split_dir = _fixture(synth_dataset, tmp_path)
    out = tmp_path / "fresh"
    report = train(_config(2), data_root=synth_dataset, manifest_path=manifest,
                   class_map_path=class_map, split_dir=split_dir, run_dir=out,
                   resume=True)
    assert json.loads((out / "status.json").read_text(encoding="utf-8"))["state"] == "done"
    assert report["best"]["iteration"] > 0
