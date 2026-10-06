"""Strict configuration schema.

Design rules encoded here, each fixing a known failure mode:

- Unknown YAML keys are an error, so a typo can never silently do nothing.
- The LR schedule has no independent ``end``: it is derived from
  ``optim.max_iters``, which removes the classic "schedule never anneals" bug
  by construction.
- Grouped runs (loco / leave_disease_out) must select checkpoints on the
  training-domain validation set -- the critical model-selection rule. It is
  not possible to configure otherwise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, MISSING
from pathlib import Path
from typing import Any, Optional

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


@dataclass
class SplitCfg:
    name: str = "standard"          # standard | loco | leave_disease_out
    fold: Optional[str] = None      # crop (loco) or "crop::disease" (leave_disease_out)


@dataclass
class DataCfg:
    root: Optional[str] = None
    manifest: str = "artifacts/manifest.csv"
    class_map: str = "artifacts/class_map.json"
    split: SplitCfg = field(default_factory=SplitCfg)
    image_size: tuple[int, int] = (512, 512)
    num_workers: int = 4
    sampler: str = "shuffle"        # shuffle | balanced


@dataclass
class ModelCfg:
    arch: str = "deeplabv3plus"     # unet | deeplabv3plus | segformer
    encoder: str = "resnet50"
    encoder_weights: Optional[str] = "imagenet"
    classes: Any = "auto"           # "auto" -> read from class_map


@dataclass
class LossCfg:
    name: str = "weighted_ce"       # ce | weighted_ce | focal | dice | ce_dice | focal_dice
    class_weights: Any = "auto"     # "auto" | "none" | list[float]
    ignore_index: int = 255
    dice_weight: float = 0.0
    # Cap on the rare/common class-weight ratio. Uncapped inverse frequency gave
    # background weight 0.0022 against 1.017 for disease (465x), which made
    # over-segmenting the cheapest way to reduce the loss.
    class_weight_max_ratio: float = 15.0


@dataclass
class SchedCfg:
    type: str = "poly"              # poly | cosine
    power: float = 0.9
    warmup_iters: int = 1500


@dataclass
class OptimCfg:
    name: str = "adamw"
    lr: float = 6.0e-5
    weight_decay: float = 0.01
    max_iters: int = 20000
    batch_size: int = 8
    grad_clip: float = 1.0
    amp: bool = True
    # Extra LR multiplier for the frozen-encoder *adapter* params (EMSAM's MAA).
    # The base lr is tuned for a fully pretrained model; a zero-initialised
    # adapter must move faster to leave its identity init. 1.0 = no effect.
    adapter_lr_mult: float = 1.0
    eval_every: int = 1000
    log_every: int = 50
    checkpoint_every: int = 2000
    sched: SchedCfg = field(default_factory=SchedCfg)


@dataclass
class AugCfg:
    rung: str = "A2"                # A0..A5


@dataclass
class EvalCfg:
    bootstrap_n: int = 1000
    selection: str = "training_domain_val"
    selection_metric: str = "foreground_dice"   # foreground_dice | miou | mdice
    max_val_batches: Optional[int] = None       # cap for smoke tests


@dataclass
class RunCfg:
    id: Optional[str] = None
    seed: int = 0
    tags: list[str] = field(default_factory=list)
    out_dir: str = "runs"
    device: str = "auto"            # auto | cuda | mps | cpu


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    aug: AugCfg = field(default_factory=AugCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    # ---- (de)serialisation ----
    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        return _build(cls, data, "")

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def validate(self) -> "Config":
        validate_config(self)
        return self


# Nested-dataclass registry, module level so it is robust to PEP 563 string
# annotations under `from __future__ import annotations`.
_NESTED: dict[type, dict[str, type]] = {
    Config: {
        "run": RunCfg, "data": DataCfg, "model": ModelCfg, "loss": LossCfg,
        "optim": OptimCfg, "aug": AugCfg, "eval": EvalCfg,
    },
    DataCfg: {"split": SplitCfg},
    OptimCfg: {"sched": SchedCfg},
}

ALLOWED: dict[str, set[str]] = {
    "split": {"standard", "loco", "leave_disease_out", "oracle"},
    "arch": {"unet", "deeplabv3plus", "segformer", "upernet", "sam", "emsam", "emsam2"},
    "loss": {"ce", "weighted_ce", "focal", "dice", "ce_dice", "focal_dice"},
    "optim": {"adamw", "sgd"},
    "sched": {"poly", "cosine"},
    "aug": {"A0", "A1", "A2", "A3", "A4", "A5"},
    "selection": {"training_domain_val"},
    "device": {"auto", "cuda", "mps", "cpu"},
    "sampler": {"shuffle", "balanced"},
    "selection_metric": {"foreground_dice", "miou", "mdice"},
}


def _default_of(f) -> Any:
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:  # type: ignore[comparison-overlap]
        return f.default_factory()
    return None


def _coerce_like(default: Any, value: Any) -> Any:
    if isinstance(default, tuple):
        return tuple(value)
    if isinstance(default, list):
        return list(value)
    return value


def _build(cls: type, data: Any, path: str) -> Any:
    where = path or cls.__name__
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s): {unknown}")
    nested = _NESTED.get(cls, {})
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        if f.name in nested:
            kwargs[f.name] = _build(nested[f.name], val, f"{where}.{f.name}")
        else:
            kwargs[f.name] = _coerce_like(_default_of(f), val)
    return cls(**kwargs)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> Config:
    """Load a YAML config, optionally merging an `extends:` base, then validate."""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: top level must be a mapping")

    base_ref = raw.pop("extends", None)
    merged: dict = dict(raw)
    if base_ref:
        bp = Path(base_ref)
        if not bp.is_absolute():
            bp = p.parent / bp
        with bp.open("r", encoding="utf-8") as fh:
            base = yaml.safe_load(fh) or {}
        merged = _deep_merge(base, raw)
    return Config.from_dict(merged).validate()


def validate_config(cfg: Config) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ConfigError(msg)

    need(cfg.data.split.name in ALLOWED["split"],
         f"data.split.name must be one of {sorted(ALLOWED['split'])}")
    need(cfg.data.split.name == "standard" or bool(cfg.data.split.fold),
         "data.split.fold is required for loco / leave_disease_out runs")
    need(cfg.model.arch in ALLOWED["arch"],
         f"model.arch must be one of {sorted(ALLOWED['arch'])}")
    need(cfg.loss.name in ALLOWED["loss"],
         f"loss.name must be one of {sorted(ALLOWED['loss'])}")
    need(cfg.loss.ignore_index == 255,
         "loss.ignore_index must be 255 (reserved sentinel; never a real class id)")
    need(cfg.optim.name in ALLOWED["optim"],
         f"optim.name must be one of {sorted(ALLOWED['optim'])}")
    need(cfg.optim.sched.type in ALLOWED["sched"],
         f"optim.sched.type must be one of {sorted(ALLOWED['sched'])}")
    need(cfg.aug.rung in ALLOWED["aug"], f"aug.rung must be one of {sorted(ALLOWED['aug'])}")
    need(cfg.optim.max_iters > 0, "optim.max_iters must be > 0")
    need(cfg.optim.batch_size > 0, "optim.batch_size must be > 0")
    need(cfg.optim.lr > 0, "optim.lr must be > 0")
    need(cfg.optim.adapter_lr_mult > 0, "optim.adapter_lr_mult must be > 0")
    need(len(tuple(cfg.data.image_size)) == 2, "data.image_size must be [H, W]")
    need(cfg.eval.selection in ALLOWED["selection"],
         "eval.selection must be 'training_domain_val' (never select on the held-out domain)")
    need(cfg.run.device in ALLOWED["device"],
         f"run.device must be one of {sorted(ALLOWED['device'])}")
    need(cfg.data.sampler in ALLOWED["sampler"],
         f"data.sampler must be one of {sorted(ALLOWED['sampler'])}")
    need(cfg.eval.selection_metric in ALLOWED["selection_metric"],
         f"eval.selection_metric must be one of {sorted(ALLOWED['selection_metric'])}")
    need(cfg.optim.eval_every > 0 and cfg.optim.log_every > 0 and cfg.optim.checkpoint_every > 0,
         "optim.eval_every / log_every / checkpoint_every must be > 0")
    if cfg.data.split.name != "standard":
        need(cfg.eval.selection == "training_domain_val",
             "grouped runs must select checkpoints on the training-domain validation set")
