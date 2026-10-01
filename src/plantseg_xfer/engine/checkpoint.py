"""Checkpoint save / load / resume, with explicit skipped-key reporting.

The payload holds only tensors and scalars, so it loads under
``weights_only=True``. The resolved config is written separately as YAML.
"""
from __future__ import annotations

from pathlib import Path

import torch


def state_dict_report(model, state_dict: dict) -> dict:
    """Which keys are missing / unexpected / shape-mismatched."""
    own = model.state_dict()
    return {
        "missing": [k for k in own if k not in state_dict],
        "unexpected": [k for k in state_dict if k not in own],
        "shape_mismatch": [k for k in own
                           if k in state_dict and tuple(own[k].shape) != tuple(state_dict[k].shape)],
    }


def save_checkpoint(path: str | Path, *, model, iteration: int, best_metric: float,
                    config_yaml: str | None = None, optimizer=None, scaler=None,
                    extra: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "model": model.state_dict(),
        "iteration": int(iteration),
        "best_metric": float(best_metric),
        "config_yaml": config_yaml or "",
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, p)
    return p


def load_checkpoint(path: str | Path, *, model, optimizer=None, scaler=None,
                    map_location="cpu", strict: bool = True) -> dict:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    report = state_dict_report(model, payload["model"])
    if strict and (report["missing"] or report["shape_mismatch"]):
        raise RuntimeError(f"checkpoint mismatch: {report}")
    model.load_state_dict(payload["model"], strict=False)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and "scaler" in payload:
        scaler.load_state_dict(payload["scaler"])
    return {
        "iteration": int(payload.get("iteration", 0)),
        "best_metric": float(payload.get("best_metric", float("nan"))),
        "report": report,
    }
