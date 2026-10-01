"""Record, and optionally reuse, the exact software environment behind a run.

``scripts/10_freeze_env.py`` writes ``artifacts/environment.lock``; the cloud
bootstrap calls it after installing dependencies. The lock has two jobs:

1. **Evidence.** The thesis has to state the exact stack that produced the
   numbers: Python, torch, CUDA, GPU, driver, and every pinned dependency.
   ``env.json`` per run records the essentials; this records everything.

2. **Reproducibility.** ``bootstrap.sh`` installs *from* an existing lock (as a
   pip constraints file) when that lock was generated on the same operating
   system. Without this, a pod restarted halfway through the matrix could
   silently resolve a newer torch, and runs 1-20 would no longer be comparable
   with runs 21-48.

The lock is a *constraints* file rather than a requirements file: it pins the
versions of whatever the project depends on without duplicating the dependency
list. That keeps ``pyproject.toml`` the single source of truth for *what* is
needed, while the lock fixes *which version*.

Regenerate deliberately with ``REFRESH_LOCK=1 bash scripts/cloud/bootstrap.sh``.
"""
from __future__ import annotations

import platform as _platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from typing import Iterable, Optional

PROJECT_DIST = "plantseg-xfer"
PLATFORM_KEY = "# platform:"


def _norm(name: str) -> str:
    """PEP 503-style normalisation, so 'Segmentation_Models_Pytorch' matches."""
    return name.lower().replace("_", "-").strip()


def installed_packages(exclude: Iterable[str] = (PROJECT_DIST,)) -> list[str]:
    """Pinned ``name==version`` lines for the current environment.

    The project itself is excluded on purpose: a constraints file may contain
    only version pins, and an editable install would embed a machine-specific
    path that is meaningless on another pod.
    """
    skip = {_norm(n) for n in exclude}
    found: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if not name or _norm(name) in skip:
            continue
        found[name] = dist.version
    return [f"{name}=={version}"
            for name, version in sorted(found.items(), key=lambda kv: kv[0].lower())]


def _driver_version() -> Optional[str]:
    """The NVIDIA driver version, if there is an NVIDIA GPU on this machine."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[0].strip() if result.returncode == 0 and lines else None


def torch_facts() -> dict[str, Optional[str]]:
    """torch / CUDA / device, tolerating an environment without torch."""
    try:
        import torch
    except ImportError:
        return {"torch": None, "cuda": None, "device": None}
    facts: dict[str, Optional[str]] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    facts["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return facts


def describe() -> dict[str, Optional[str]]:
    """Everything a thesis appendix needs to state about the environment."""
    facts: dict[str, Optional[str]] = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": sys.platform,
        "python": _platform.python_version(),
        "machine": _platform.platform(),
    }
    facts.update(torch_facts())
    facts["driver"] = _driver_version() if facts.get("device") else None
    return facts


def render_lock(packages: list[str], facts: dict[str, Optional[str]]) -> str:
    """A constraints file: comments carry the facts, the body carries the pins."""
    header = [f"# {key}: {'n/a' if value is None else value}"
              for key, value in facts.items()]
    return "\n".join([
        "# environment.lock -- resolved software environment (generated, do not edit)",
        *header,
        '# reuse:    uv pip install -e ".[dev,torch]" -c artifacts/environment.lock',
        "# refresh:  REFRESH_LOCK=1 bash scripts/cloud/bootstrap.sh",
        "",
        *packages,
        "",
    ])


def write_lock(path: str | Path, *, packages: Optional[list[str]] = None,
               facts: Optional[dict[str, Optional[str]]] = None) -> dict:
    """Write the lock and return a summary of what went in it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    facts = describe() if facts is None else facts
    packages = installed_packages() if packages is None else packages
    path.write_text(render_lock(packages, facts), encoding="utf-8")
    return {"path": str(path), "n_packages": len(packages), **facts}


def lock_platform(path: str | Path) -> Optional[str]:
    """The ``sys.platform`` a lock was generated on, or None if unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(PLATFORM_KEY):
            return line.split(":", 1)[1].strip()
    return None


def lock_matches_platform(path: str | Path, current: Optional[str] = None) -> bool:
    """True only if the lock came from this OS, so its constraints are valid.

    A lock generated on the GPU pod pins Linux CUDA wheels; applying it on
    macOS would try to install those, so the check is deliberately strict.
    """
    recorded = lock_platform(path)
    return recorded is not None and recorded == (current or sys.platform)
