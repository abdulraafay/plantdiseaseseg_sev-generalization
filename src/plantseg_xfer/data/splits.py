"""Build the study splits from the frozen manifest.

Three tracks:

* ``standard``          -- official train/val/test on the deduplicated, eligible subset (closed-set benchmark).
* ``loco``              -- leave-one-crop-out: test = *all* surviving images of one crop;
                           train = official Training images of the other crops;
                           val = official Validation images of the other crops (training-domain validation).
* ``leave_disease_out`` -- test = all images of one (crop, disease); train/val = everything else.
* ``oracle``            -- like LOCO but the held-out crop is *also* trained on; test = that crop's
                           official Test portion (the in-domain reference for the generalisation gap).

Every split is validated by :func:`validate_split`, which enforces the leakage
invariants. Splits are written as sorted JSON so their hashes are stable.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..logging_utils import get_logger

log = get_logger("plantseg_xfer.splits")

LOCO_MIN_DISEASES = 2
DEFAULT_MIN_IMAGES = 50


class SplitError(ValueError):
    """Raised when a split violates an invariant."""


def slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_")


@dataclass
class SplitDef:
    name: str                       # standard | loco | leave_disease_out | oracle
    fold: str | None
    train: list[str]
    val: list[str]
    test: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def counts(self) -> dict:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def to_dict(self, class_ids: list[int]) -> dict:
        return {
            "name": self.name,
            "fold": self.fold,
            "class_ids": list(class_ids),
            "num_classes": len(class_ids) + 1,          # + background
            "train": sorted(self.train),
            "val": sorted(self.val),
            "test": sorted(self.test),
            "counts": self.counts,
            "meta": self.meta,
        }


def load_split(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SplitError(f"split not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------

def surviving(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["dup_keep"]].reset_index(drop=True)


def loco_crops(df: pd.DataFrame, min_images: int = DEFAULT_MIN_IMAGES,
               min_diseases: int = LOCO_MIN_DISEASES) -> list[str]:
    """Crops with at least ``min_diseases`` diseases holding ``min_images`` images."""
    s = surviving(df)
    counts = s.groupby(["plant", "disease"]).size()
    qualifying = counts[counts >= min_images]
    per_crop = qualifying.groupby("plant").size()
    return sorted(per_crop[per_crop >= min_diseases].index.tolist())


def disease_classes(df: pd.DataFrame, min_images: int = DEFAULT_MIN_IMAGES) -> list[tuple[str, str]]:
    s = surviving(df)
    counts = s.groupby(["plant", "disease"]).size()
    return sorted(counts[counts >= min_images].index.tolist())


def _paths(frame: pd.DataFrame) -> list[str]:
    return frame["image_path"].tolist()


def standard_split(df: pd.DataFrame) -> SplitDef:
    m = df["dup_keep"] & df["train_eligible"]
    return SplitDef(
        name="standard", fold=None,
        train=_paths(df[m & (df["split"] == "train")]),
        val=_paths(df[m & (df["split"] == "val")]),
        test=_paths(df[m & (df["split"] == "test")]),
        meta={"rule": "official split, deduplicated, train-eligible only"},
    )


def loco_split(df: pd.DataFrame, crop: str) -> SplitDef:
    eligible = df["dup_keep"] & df["train_eligible"]
    other = df["plant"] != crop
    return SplitDef(
        name="loco", fold=crop,
        train=_paths(df[eligible & other & (df["split"] == "train")]),
        val=_paths(df[eligible & other & (df["split"] == "val")]),
        test=_paths(df[df["dup_keep"] & (df["plant"] == crop)]),
        meta={"held_out_crop": crop,
              "rule": "test = all surviving images of the held-out crop; "
                      "train/val = official Training/Validation of the other crops"},
    )


def oracle_split(df: pd.DataFrame, crop: str) -> SplitDef:
    eligible = df["dup_keep"] & df["train_eligible"]
    return SplitDef(
        name="oracle", fold=crop,
        train=_paths(df[eligible & (df["split"] == "train")]),
        val=_paths(df[eligible & (df["split"] == "val")]),
        test=_paths(df[df["dup_keep"] & (df["plant"] == crop) & (df["split"] == "test")]),
        meta={"held_out_crop": crop,
              "rule": "in-domain reference: trains on every crop, tests on the crop's official Test portion"},
    )


def leave_disease_out_splits(df: pd.DataFrame,
                             min_images: int = DEFAULT_MIN_IMAGES) -> list[SplitDef]:
    eligible = df["dup_keep"] & df["train_eligible"]
    out: list[SplitDef] = []
    for crop, disease in disease_classes(df, min_images):
        held = (df["plant"] == crop) & (df["disease"] == disease)
        out.append(SplitDef(
            name="leave_disease_out", fold=f"{crop}::{disease}",
            train=_paths(df[eligible & (df["split"] == "train") & ~held]),
            val=_paths(df[eligible & (df["split"] == "val") & ~held]),
            test=_paths(df[df["dup_keep"] & held]),
            meta={"held_out_crop": crop, "held_out_disease": disease,
                  "rule": "test = all images of one (crop, disease); the crop stays in training"},
        ))
    return out


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_split(df: pd.DataFrame, sp: SplitDef) -> None:
    """Enforce the leakage invariants; raise SplitError on any violation."""
    where = f"{sp.name}/{sp.fold}"
    idx = df.set_index("image_path", drop=False)
    tr, va, te = set(sp.train), set(sp.val), set(sp.test)

    known = set(df["image_path"])
    unknown = (tr | va | te) - known
    if unknown:
        raise SplitError(f"{where}: {len(unknown)} unknown paths, e.g. {sorted(unknown)[:2]}")

    for a, b, la, lb in ((tr, va, "train", "val"), (tr, te, "train", "test"), (va, te, "val", "test")):
        overlap = a & b
        if overlap:
            raise SplitError(f"{where}: {la} and {lb} overlap on {len(overlap)} images")

    for label, paths in (("train", tr), ("val", va), ("test", te)):
        if paths and not bool(idx.loc[sorted(paths), "dup_keep"].all()):
            raise SplitError(f"{where}: {label} contains dropped duplicates")

    if (tr | va) and not bool(idx.loc[sorted(tr | va), "train_eligible"].all()):
        raise SplitError(f"{where}: train/val contains images that are not train-eligible")

    # no *confirmed* duplicate cluster may straddle train and test
    def confirmed_ids(paths: set[str]) -> set[int]:
        if not paths:
            return set()
        ids = {int(v) for v in idx.loc[sorted(paths), "dup_cluster_id"]}
        ids.discard(-1)
        return ids

    shared = confirmed_ids(tr) & confirmed_ids(te)
    if shared:
        raise SplitError(f"{where}: {len(shared)} duplicate clusters span train and test")

    if sp.name == "loco":
        crop = sp.meta["held_out_crop"]
        crops_used = set(idx.loc[sorted(tr | va), "plant"]) if (tr | va) else set()
        if crop in crops_used:
            raise SplitError(f"{where}: held-out crop {crop!r} also appears in train/val")
        expected = set(df.loc[df["dup_keep"] & (df["plant"] == crop), "image_path"])
        if te != expected:
            raise SplitError(f"{where}: test is not exactly the held-out crop "
                             f"({len(te)} vs {len(expected)})")
        if va and tr:
            crops_val = set(idx.loc[sorted(va), "plant"])
            crops_train = set(idx.loc[sorted(tr), "plant"])
            if not crops_val <= crops_train:
                raise SplitError(f"{where}: val crops are not a subset of train crops")

    if sp.name == "leave_disease_out":
        crop, disease = sp.meta["held_out_crop"], sp.meta["held_out_disease"]
        used = idx.loc[sorted(tr | va)] if (tr | va) else None
        if used is not None and bool(((used["plant"] == crop) & (used["disease"] == disease)).any()):
            raise SplitError(f"{where}: held-out disease {crop}/{disease} leaks into train/val")
        expected = set(df.loc[df["dup_keep"] & (df["plant"] == crop) & (df["disease"] == disease),
                             "image_path"])
        if te != expected:
            raise SplitError(f"{where}: test is not exactly the held-out disease")

    if sp.name == "standard":
        for label, paths in (("train", tr), ("val", va), ("test", te)):
            if paths and set(idx.loc[sorted(paths), "split"]) != {label}:
                raise SplitError(f"{where}: {label} does not follow the official split")


def validate_all(df: pd.DataFrame, splits: list[SplitDef]) -> None:
    for sp in splits:
        validate_split(df, sp)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

def all_splits(df: pd.DataFrame, min_images: int = DEFAULT_MIN_IMAGES) -> list[SplitDef]:
    crops = loco_crops(df, min_images=min_images)
    splits = [standard_split(df)]
    splits += [loco_split(df, c) for c in crops]
    splits += [oracle_split(df, c) for c in crops]
    splits += leave_disease_out_splits(df, min_images=min_images)
    return splits


def write_splits(df: pd.DataFrame, out_dir: str | Path, class_ids: list[int],
                 min_images: int = DEFAULT_MIN_IMAGES, validate: bool = True) -> dict:
    out = Path(out_dir)
    for sub in ("loco", "leave_disease_out", "oracle"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    splits = all_splits(df, min_images=min_images)
    if validate:
        validate_all(df, splits)

    written = []
    for sp in splits:
        if sp.name == "standard":
            rel = Path("standard.json")
        elif sp.name == "loco":
            rel = Path("loco") / f"fold_{slug(sp.fold)}.json"
        elif sp.name == "oracle":
            rel = Path("oracle") / f"fold_{slug(sp.fold)}.json"
        else:
            rel = Path("leave_disease_out") / f"fold_{slug(sp.fold)}.json"
        (out / rel).write_text(json.dumps(sp.to_dict(class_ids), indent=2) + "\n", encoding="utf-8")
        written.append(rel)

    crops = loco_crops(df, min_images=min_images)
    ldo = leave_disease_out_splits(df, min_images=min_images)
    summary = {
        "n_splits": len(splits),
        "n_loco_folds": len(crops),
        "loco_crops": crops,
        "n_leave_disease_out_folds": len(ldo),
        "n_oracle_folds": len(crops),
        "standard_counts": standard_split(df).counts,
        "files": [str(p) for p in written],
        "out_dir": str(out),
    }
    log.info("wrote %d splits to %s", len(splits), out)
    return summary
