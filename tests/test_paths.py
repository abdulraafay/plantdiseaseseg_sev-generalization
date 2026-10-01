"""Path resolution must find the dataset on a pod without the caller having to
source .cloud_env first -- otherwise `make measure` fails with a confusing
"missing <repo>/plantseg/..." error."""
from __future__ import annotations

from pathlib import Path

import pytest

from plantseg_xfer import paths


def test_cloud_env_value_parses_export_lines(tmp_path, monkeypatch):
    env = tmp_path / ".cloud_env"
    env.write_text(
        "# written by bootstrap\n"
        'export PLANTSEG_ROOT="/data/plantseg"\n'
        "export HF_HOME=/data/.cache/huggingface\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(paths, "CLOUD_ENV", env)
    assert paths._cloud_env_value("PLANTSEG_ROOT") == "/data/plantseg"
    assert paths._cloud_env_value("HF_HOME") == "/data/.cache/huggingface"
    assert paths._cloud_env_value("NOT_THERE") is None


def test_missing_cloud_env_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CLOUD_ENV", tmp_path / "absent")
    assert paths._cloud_env_value("PLANTSEG_ROOT") is None


def test_data_root_falls_back_to_cloud_env(tmp_path, monkeypatch):
    env = tmp_path / ".cloud_env"
    env.write_text('export PLANTSEG_ROOT="/data/plantseg"\n', encoding="utf-8")
    monkeypatch.setattr(paths, "CLOUD_ENV", env)
    monkeypatch.delenv("PLANTSEG_ROOT", raising=False)
    assert paths.data_root() == Path("/data/plantseg")


def test_environment_variable_wins_over_cloud_env(tmp_path, monkeypatch):
    env = tmp_path / ".cloud_env"
    env.write_text('export PLANTSEG_ROOT="/from/file"\n', encoding="utf-8")
    monkeypatch.setattr(paths, "CLOUD_ENV", env)
    monkeypatch.setenv("PLANTSEG_ROOT", "/from/env")
    assert paths.data_root() == Path("/from/env")


def test_data_root_defaults_to_project_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CLOUD_ENV", tmp_path / "absent")
    monkeypatch.delenv("PLANTSEG_ROOT", raising=False)
    assert paths.data_root() == paths.PROJECT_ROOT / "plantseg"


def test_no_script_hardcodes_the_dataset_default():
    """A script that writes ``PROJECT_ROOT / "plantseg"`` silently ignores
    .cloud_env and then fails on a pod with a confusing "missing <repo>/plantseg"
    error. Every entry point must go through paths.data_root()."""
    offenders = [
        p.name
        for p in (paths.PROJECT_ROOT / "scripts").rglob("*.py")
        if 'PROJECT_ROOT / "plantseg"' in p.read_text(encoding="utf-8")
    ]
    assert not offenders, f"these scripts bypass paths.data_root(): {offenders}"
