"""Read and validate ``Metadata.csv``.

Verified facts about PlantSeg (asserted in code, not assumed):

- ``Split`` is capitalised: Training / Validation / Test.
- ``Index`` is a global disease id in ``0..114``, one per disease.
- Mask convention: ``0`` = background, disease ``i`` = ``Index + 1`` (1..115).
- GT severity = fraction of nonzero mask pixels == ``Mask ratio``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_MAP = {"Training": "train", "Validation": "val", "Test": "test"}
REQUIRED = [
    "Name", "Index", "Plant", "Disease", "Resolution", "Label file",
    "Mask ratio", "URL", "License", "Split",
]
MASK_VALUE_OFFSET = 1  # disease i -> mask value i + 1
N_DISEASES = 115
MAX_INDEX = N_DISEASES - 1


class MetadataError(ValueError):
    """Raised when Metadata.csv is missing, malformed or inconsistent."""


def _parse_resolution(text: str) -> tuple[int, int]:
    t = str(text).strip().lower().replace(" ", "")
    if "x" not in t:
        raise MetadataError(f"cannot parse resolution: {text!r}")
    w, h = t.split("x")[:2]
    return int(w), int(h)


def load_metadata(csv_path: str | Path, data_root: str | Path,
                  verify_paths: bool = True) -> pd.DataFrame:
    """Return a normalised metadata frame with image/mask paths and geometry."""
    csv_path = Path(csv_path)
    data_root = Path(data_root)
    if not csv_path.exists():
        raise MetadataError(f"metadata not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise MetadataError(f"Metadata.csv is missing columns: {missing}")

    df = df.copy()
    df["name"] = df["Name"].astype(str).str.strip()
    df["label_file"] = df["Label file"].astype(str).str.strip()
    df["plant"] = df["Plant"].astype(str).str.strip()
    df["disease"] = df["Disease"].astype(str).str.strip()
    df["index"] = df["Index"].astype(int)
    df["mask_ratio"] = df["Mask ratio"].astype(float)
    df["split"] = df["Split"].astype(str).str.strip().map(SPLIT_MAP)

    if df["split"].isna().any():
        bad = sorted(set(df.loc[df["split"].isna(), "Split"].astype(str)))
        raise MetadataError(f"unknown Split values: {bad}")

    res = df["Resolution"].map(_parse_resolution)
    df["res_w"] = [w for w, _ in res]
    df["res_h"] = [h for _, h in res]
    df["aspect"] = df["res_w"] / df["res_h"]
    df["aspect_class"] = np.where(df["aspect"] > 1.02, "landscape",
                                  np.where(df["aspect"] < 0.98, "portrait", "square"))

    df["image_path"] = "images/" + df["split"] + "/" + df["name"]
    df["mask_path"] = "annotations/" + df["split"] + "/" + df["label_file"]

    _check_integrity(df, data_root, verify_paths)
    return df.reset_index(drop=True)


def _check_integrity(df: pd.DataFrame, data_root: Path, verify_paths: bool) -> None:
    # one index per disease, and index within range
    per_disease = df.groupby("disease")["index"].nunique()
    if int(per_disease.max()) != 1:
        offenders = per_disease[per_disease > 1].index.tolist()[:5]
        raise MetadataError(f"diseases with more than one Index: {offenders}")
    if df["index"].min() < 0 or df["index"].max() > MAX_INDEX:
        raise MetadataError(f"Index out of range 0..{MAX_INDEX}")
    if df["mask_ratio"].min() < 0 or df["mask_ratio"].max() > 1:
        raise MetadataError("Mask ratio outside [0, 1]")
    if df["image_path"].duplicated().any() or df["mask_path"].duplicated().any():
        raise MetadataError("duplicate image or mask paths")

    if verify_paths:
        missing_img = [p for p in df["image_path"] if not (data_root / p).exists()]
        missing_msk = [p for p in df["mask_path"] if not (data_root / p).exists()]
        if missing_img or missing_msk:
            raise MetadataError(
                f"missing files: {len(missing_img)} images, {len(missing_msk)} masks; "
                f"e.g. {(missing_img + missing_msk)[:3]} (data_root={data_root})"
            )


def crop_disease_counts(df: pd.DataFrame) -> pd.Series:
    """Number of images per (plant, disease)."""
    return df.groupby(["plant", "disease"]).size().rename("num_images")


def read_mask(data_root: str | Path, mask_path: str) -> np.ndarray:
    """Read a mask as a uint8 label map (values 0..115)."""
    from PIL import Image

    arr = np.asarray(Image.open(Path(data_root) / mask_path))
    if arr.ndim != 2:
        raise MetadataError(f"mask is not single-channel: {mask_path} shape={arr.shape}")
    return arr.astype(np.uint8, copy=False)


def verify_severity(df: pd.DataFrame, data_root: str | Path, n: int = 200,
                    seed: int = 0, tol: float = 1e-3) -> int:
    """Assert recomputed (mask != 0).mean == Mask ratio on n random masks."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    bad: list[tuple[str, float, float]] = []
    for i in idx:
        row = df.iloc[int(i)]
        mask = read_mask(data_root, row["mask_path"])
        observed = float((mask != 0).mean())
        if abs(observed - float(row["mask_ratio"])) > tol:
            bad.append((str(row["name"]), observed, float(row["mask_ratio"])))
    if bad:
        raise MetadataError(f"severity mismatch on {len(bad)}/{len(idx)} masks, e.g. {bad[:3]}")
    return int(len(idx))


def verify_mask_values(df: pd.DataFrame, data_root: str | Path, n: int = 200,
                       seed: int = 0) -> int:
    """Assert disease pixels use ``Index + 1`` on n random masks."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
    bad: list[tuple[str, list[int], int]] = []
    for i in idx:
        row = df.iloc[int(i)]
        mask = read_mask(data_root, row["mask_path"])
        values = sorted(int(v) for v in np.unique(mask) if v != 0)
        expected = int(row["index"]) + MASK_VALUE_OFFSET
        if values != [expected]:
            bad.append((str(row["name"]), values, expected))
    if bad:
        raise MetadataError(f"mask-value mismatch on {len(bad)}/{len(idx)} masks, e.g. {bad[:3]}")
    return int(len(idx))
