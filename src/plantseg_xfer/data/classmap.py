"""The class map: the single source of truth for label ids.

- ``0`` is background (a real, learned class).
- Selected diseases get ids ``1..K``.
- Everything else is the ignore sentinel ``255`` (never a real class id).

The map is built from a minimum-images floor and is frozen into
``artifacts/class_map.json``; every other module reads it rather than
re-deriving class ids.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metadata import MASK_VALUE_OFFSET, MetadataError, crop_disease_counts

BACKGROUND_ID = 0
IGNORE_INDEX = 255
LUT_SIZE = 256


class ClassMapError(ValueError):
    """Raised when a class map is malformed or inconsistent."""


def build_class_map(df: pd.DataFrame, min_images: int = 50) -> dict:
    """Build the class map from a metadata frame.

    Class ids are assigned by sorting (plant, disease) so the mapping is
    deterministic and human-readable.
    """
    counts = crop_disease_counts(df)
    if min_images < 1:
        raise ClassMapError("min_images must be >= 1")

    selected = counts[counts >= min_images].reset_index()
    excluded = counts[counts < min_images].reset_index()

    # one index per (plant, disease) is guaranteed by metadata integrity
    index_of = df.groupby(["plant", "disease"])["index"].first()
    selected["index"] = [int(index_of[(p, d)]) for p, d in zip(selected["plant"], selected["disease"])]
    excluded["index"] = [int(index_of[(p, d)]) for p, d in zip(excluded["plant"], excluded["disease"])]

    selected = selected.sort_values(["plant", "disease"]).reset_index(drop=True)
    selected["class_id"] = np.arange(1, len(selected) + 1, dtype=int)
    selected["mask_value"] = selected["index"] + MASK_VALUE_OFFSET
    excluded = excluded.sort_values(["plant", "disease"]).reset_index(drop=True)
    excluded["mask_value"] = excluded["index"] + MASK_VALUE_OFFSET

    if (selected["mask_value"] == IGNORE_INDEX).any():
        raise ClassMapError("a selected disease maps to the reserved ignore value 255")
    if selected["mask_value"].duplicated().any():
        raise ClassMapError("duplicate mask_value in the class map")

    classes = [
        {
            "class_id": int(r.class_id),
            "plant": str(r.plant),
            "disease": str(r.disease),
            "index": int(r.index),
            "mask_value": int(r.mask_value),
            "num_images": int(r.num_images),
        }
        for r in selected.itertuples(index=False)
    ]
    excluded_list = [
        {
            "plant": str(r.plant),
            "disease": str(r.disease),
            "index": int(r.index),
            "mask_value": int(r.mask_value),
            "num_images": int(r.num_images),
        }
        for r in excluded.sort_values(["plant", "disease"]).itertuples(index=False)
    ]

    cmap = {
        "min_images": int(min_images),
        "background_id": BACKGROUND_ID,
        "ignore_index": IGNORE_INDEX,
        "mask_value_offset": MASK_VALUE_OFFSET,
        "num_diseases": len(classes),
        "num_classes": len(classes) + 1,  # + background
        "classes": classes,
        "excluded": excluded_list,
        "by_index": {str(c["index"]): c["class_id"] for c in classes},
        "by_mask_value": {str(c["mask_value"]): c["class_id"] for c in classes},
    }
    return cmap


def remap_lut(cmap: dict) -> np.ndarray:
    """Return a 256-entry uint8 lookup: raw mask value -> new class id."""
    lut = np.full(LUT_SIZE, IGNORE_INDEX, dtype=np.uint8)
    lut[BACKGROUND_ID] = BACKGROUND_ID
    for c in cmap["classes"]:
        lut[int(c["mask_value"])] = int(c["class_id"])
    # sanity: sentinel is never a real class, background maps to itself
    if int(lut[IGNORE_INDEX]) != IGNORE_INDEX:
        raise ClassMapError("lookup table maps 255 to a real class")
    return lut


def num_classes(cmap: dict) -> int:
    return int(cmap["num_classes"])


def apply_lut(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Map a raw label map through the class-map lookup (255 = ignore)."""
    m = np.asarray(mask)
    if m.dtype != np.uint8:
        m = m.astype(np.uint8, copy=False)
    lut = np.asarray(lut)
    if lut.shape[0] != LUT_SIZE:
        raise ClassMapError(f"lookup table must have {LUT_SIZE} entries")
    return lut[m].astype(np.int64)


def class_table(cmap: dict) -> pd.DataFrame:
    """Convenience frame of the selected classes (for reports)."""
    return pd.DataFrame(cmap["classes"])


def save_class_map(cmap: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(cmap, fh, indent=2)
        fh.write("\n")


def load_class_map(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise ClassMapError(f"class map not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        cmap = json.load(fh)
    if cmap.get("ignore_index") != IGNORE_INDEX:
        raise ClassMapError("class map has an unexpected ignore_index")
    return cmap
