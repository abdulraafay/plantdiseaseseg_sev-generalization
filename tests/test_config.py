from __future__ import annotations

import pytest

from plantseg_xfer.config import Config, ConfigError, load_config

BASE = """
run: {seed: 3}
data:
  split: {name: standard, fold: null}
optim: {max_iters: 1234}
"""


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_load():
    cfg = Config().validate()
    assert cfg.optim.max_iters == 20000
    assert cfg.loss.ignore_index == 255
    assert cfg.aug.rung == "A2"
    assert cfg.eval.selection == "training_domain_val"


def test_extends_and_override(tmp_path):
    _write(tmp_path, "_base.yaml", BASE)
    child = _write(tmp_path, "child.yaml", "extends: _base.yaml\nrun: {seed: 9}\noptim: {max_iters: 5000}\n")
    cfg = load_config(child)
    assert cfg.run.seed == 9
    assert cfg.optim.max_iters == 5000
    assert cfg.data.split.name == "standard"


def test_unknown_key_is_rejected(tmp_path):
    p = _write(tmp_path, "bad.yaml", "optim: {max_iters: 10, lr_typo: 0.1}\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(p)


def test_unknown_top_level_key_is_rejected(tmp_path):
    p = _write(tmp_path, "bad.yaml", "optimiser: {max_iters: 10}\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(p)


def test_grouped_run_requires_fold(tmp_path):
    p = _write(tmp_path, "loco.yaml", "data: {split: {name: loco}}\n")
    with pytest.raises(ConfigError, match="fold is required"):
        load_config(p)


def test_ignore_index_is_pinned(tmp_path):
    p = _write(tmp_path, "bad.yaml", "loss: {ignore_index: 254}\n")
    with pytest.raises(ConfigError, match="ignore_index"):
        load_config(p)


def test_image_size_is_tuple(tmp_path):
    p = _write(tmp_path, "cfg.yaml", "data: {image_size: [256, 320]}\n")
    cfg = load_config(p)
    assert cfg.data.image_size == (256, 320)


def test_resolved_config_roundtrip(tmp_path):
    cfg = Config().validate()
    p = tmp_path / "resolved.yaml"
    cfg.save(p)
    assert load_config(p).to_dict() == cfg.to_dict()
