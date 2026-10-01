"""The environment lock is both evidence for the thesis and a guard against a
pod restart silently changing dependency versions halfway through the matrix.
"""
from __future__ import annotations

import re

from plantseg_xfer.environment import (installed_packages, lock_matches_platform,
                                       lock_platform, render_lock, write_lock)

PIN = re.compile(r"^[A-Za-z0-9._-]+==\S+$")


def test_installed_packages_are_pins_without_the_project():
    packages = installed_packages()
    assert packages, "the test environment must have dependencies installed"
    for line in packages:
        assert PIN.match(line), f"not a version pin: {line!r}"
    # the project itself must never appear: a constraints file may not contain
    # an editable/path requirement, which would embed a machine-specific path
    assert not any(line.lower().startswith("plantseg-xfer") for line in packages)
    assert packages == sorted(packages, key=str.lower)


def test_render_lock_records_the_facts_and_the_pins():
    facts = {"generated": "2026-01-01T00:00:00+00:00", "platform": "linux",
             "python": "3.11.9", "torch": "2.8.0", "cuda": "12.8",
             "device": "NVIDIA L40S", "driver": "570.1", "machine": "x86_64"}
    text = render_lock(["numpy==1.26.4", "torch==2.8.0"], facts)
    assert "# platform: linux" in text
    assert "# device: NVIDIA L40S" in text
    assert "# driver: 570.1" in text
    assert "torch==2.8.0" in text
    assert text.endswith("\n")


def test_write_lock_then_read_it_back(tmp_path):
    out = tmp_path / "environment.lock"
    summary = write_lock(out, packages=["torch==2.8.0"],
                         facts={"platform": "linux", "python": "3.11.9"})
    assert out.exists()
    assert summary["n_packages"] == 1
    assert lock_platform(out) == "linux"
    # a lock generated on the GPU pod pins Linux CUDA wheels; applying it on
    # macOS would try to install those, so the platform check must be strict
    assert lock_matches_platform(out, "linux")
    assert not lock_matches_platform(out, "darwin")


def test_missing_or_malformed_lock_is_not_trusted(tmp_path):
    missing = tmp_path / "nope.lock"
    assert lock_platform(missing) is None
    assert not lock_matches_platform(missing, "linux")

    malformed = tmp_path / "bad.lock"
    malformed.write_text("torch==2.8.0\n", encoding="utf-8")
    assert lock_platform(malformed) is None
    assert not lock_matches_platform(malformed, "linux")
