"""Path resolution.

The only environment-dependent setting is the dataset root. Everything else is
derived from the project root, so the identical code runs locally and in the
cloud.
"""
from __future__ import annotations

import os
from pathlib import Path

# .../Code/src/plantseg_xfer/paths.py  ->  parents[2] == .../Code
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Written by scripts/cloud/bootstrap.sh on a pod and sourced by the cloud shell
# scripts. Read here too so a *manually* run script (make measure, make eval)
# finds the dataset without the caller having to source it first.
CLOUD_ENV: Path = PROJECT_ROOT / ".cloud_env"


def _cloud_env_value(key: str) -> str | None:
    """Read one KEY from .cloud_env, if that file exists.

    Deliberately a tiny parser: the file only ever holds simple
    ``export KEY="value"`` lines, and shell-sourcing it would not be portable.
    """
    if not CLOUD_ENV.exists():
        return None
    for raw in CLOUD_ENV.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        name, sep, value = line.partition("=")
        if sep and name.strip() == key:
            return value.strip().strip('"').strip("'") or None
    return None


def data_root() -> Path:
    """Dataset root: $PLANTSEG_ROOT, else .cloud_env, else <project>/plantseg."""
    env = os.environ.get("PLANTSEG_ROOT") or _cloud_env_value("PLANTSEG_ROOT")
    return Path(env).expanduser().resolve() if env else (PROJECT_ROOT / "plantseg")


def artifacts_dir() -> Path:
    return PROJECT_ROOT / "artifacts"


def configs_dir() -> Path:
    return PROJECT_ROOT / "configs"


def runs_dir() -> Path:
    return PROJECT_ROOT / "runs"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve(path: str | Path) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
