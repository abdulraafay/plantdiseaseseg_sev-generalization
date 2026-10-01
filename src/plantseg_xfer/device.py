"""Device resolution and AMP policy.

The *only* place in the codebase that knows about CUDA / MPS / CPU. Everything
else is device-agnostic, so the identical code runs on a Mac (MPS) and on a
cloud GPU (CUDA).
"""
from __future__ import annotations

VALID_DEVICES = ("auto", "cuda", "mps", "cpu")


def resolve_device(preference: str = "auto") -> str:
    """Resolve ``auto`` to 'cuda', 'mps' or 'cpu' (in that order of preference)."""
    pref = (preference or "auto").lower()
    if pref not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {preference!r}")
    try:
        import torch
    except ImportError:                                   # data-only environments
        return "cpu"
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def supports_amp(device: str) -> bool:
    """Mixed precision is enabled on CUDA only (MPS autocast is limited)."""
    return str(device).startswith("cuda")
