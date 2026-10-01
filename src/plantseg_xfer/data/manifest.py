"""Build ``artifacts/manifest.csv`` -- the one table every other module reads.

Order of operations matters: exact duplicates are collapsed **before** the
class floor is applied, so that ">= min_images" counts distinct images.

Manifest columns
----------------
image_path, mask_path      relative to the dataset root
name, plant, disease       identity
index                      global disease id (0..114)
mask_value                 raw mask label for the disease (index + 1)
class_id                   remapped id (1..K), or 255 (ignore / not trained)
train_eligible             class_id != 255 AND dup_keep
severity_gt                GT severity = fraction of nonzero mask pixels
split                      official split: train / val / test
res_w, res_h, aspect, aspect_class
phash                      dHash (hex); "-" when dedup is disabled
cluster_id                 near-duplicate cluster (Hamming <= max_distance)
exact_cluster_id           identical-hash cluster (Hamming == 0)
dup_cluster_size           size of the exact cluster
dup_keep                   True if this image survives deduplication

Changing the subset = re-running this script; no model code changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..logging_utils import get_logger
from .classmap import IGNORE_INDEX, build_class_map, remap_lut, save_class_map
from .dedup import (DEFAULT_HASH_SIZE, DEFAULT_MAX_DISTANCE, cluster_hashes,
                    collapse_duplicates, compute_hashes, cross_boundary_clusters,
                    exact_clusters, summarise_clusters)
from .metadata import load_metadata, verify_mask_values, verify_severity

log = get_logger("plantseg_xfer.manifest")

MANIFEST_COLUMNS = [
    "image_path", "mask_path", "name", "plant", "disease", "index", "mask_value",
    "class_id", "train_eligible", "severity_gt", "split",
    "res_w", "res_h", "aspect", "aspect_class",
    "phash", "cluster_id", "exact_cluster_id", "dup_cluster_id",
    "dup_cluster_size", "dup_keep",
]


class ManifestError(ValueError):
    """Raised when the manifest cannot be built or is inconsistent."""


def build_manifest(data_root: str | Path, out_csv: str | Path,
                   class_map_path: str | Path, min_images: int = 50,
                   dedup: bool = True, dedup_policy: str = "collapse",
                   dedup_max_image_mad: float = 1.0,
                   hash_size: int = DEFAULT_HASH_SIZE,
                   max_distance: int = DEFAULT_MAX_DISTANCE, workers: int = 8,
                   verify_n: int = 200, seed: int = 0) -> dict:
    data_root = Path(data_root)
    out_csv = Path(out_csv)

    log.info("loading metadata from %s", data_root / "Metadata.csv")
    df = load_metadata(data_root / "Metadata.csv", data_root)

    if verify_n > 0:
        n_sev = verify_severity(df, data_root, n=verify_n, seed=seed)
        n_val = verify_mask_values(df, data_root, n=verify_n, seed=seed)
        log.info("verified severity on %d masks and mask values on %d masks", n_sev, n_val)

    # ---- deduplication (before the class floor) ----
    dedup_summary: dict = {}
    if dedup:
        log.info("computing dHash for %d images (workers=%d)", len(df), workers)
        hashes = compute_hashes([data_root / p for p in df["image_path"]],
                                workers=workers, hash_size=hash_size)
        df["phash"] = [f"{int(h):016x}" for h in hashes]
        df["cluster_id"] = cluster_hashes(hashes, max_distance=max_distance)

        ex = exact_clusters(hashes)
        df["exact_cluster_id"] = ex
        counts = pd.Series(ex).value_counts()
        df["dup_cluster_size"] = pd.Series(ex).map(counts).to_numpy()

        if dedup_policy == "collapse":
            log.info("collapsing confirmed duplicates (max_image_mad=%.2f)", dedup_max_image_mad)
            keep, dup_ids, collapse_stats = collapse_duplicates(
                df, data_root, ex, max_image_mad=dedup_max_image_mad)
        elif dedup_policy == "none":
            keep = np.ones(len(df), dtype=bool)
            dup_ids = np.full(len(df), -1, dtype=np.int64)
            collapse_stats = {}
        else:
            raise ManifestError(f"unknown dedup_policy: {dedup_policy!r}")
        df["dup_keep"] = keep
        df["dup_cluster_id"] = dup_ids

        dedup_summary = summarise_clusters(df, df["cluster_id"].to_numpy())
        dedup_summary["collapse"] = collapse_stats
        dedup_summary["n_cross_boundary_clusters"] = int(
            len(cross_boundary_clusters(df, df["cluster_id"].to_numpy())))
    else:
        df["phash"] = "-"
        df["cluster_id"] = np.arange(len(df), dtype=np.int64)
        df["exact_cluster_id"] = np.arange(len(df), dtype=np.int64)
        df["dup_cluster_id"] = -1
        df["dup_cluster_size"] = 1
        df["dup_keep"] = True

    # ---- class floor on the surviving (deduplicated) images ----
    study = df[df["dup_keep"]].copy()
    log.info("building class map on %d surviving images (min_images=%d)",
             len(study), min_images)
    cmap = build_class_map(study, min_images=min_images)
    save_class_map(cmap, class_map_path)

    lut = remap_lut(cmap)
    df["mask_value"] = (df["index"].astype(int) + 1).astype(int)
    df["class_id"] = lut[df["mask_value"].to_numpy()].astype(int)
    df["train_eligible"] = (df["class_id"] != IGNORE_INDEX) & df["dup_keep"].to_numpy()
    df["severity_gt"] = df["mask_ratio"].astype(float)

    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ManifestError(f"manifest is missing columns: {missing}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[MANIFEST_COLUMNS].to_csv(out_csv, index=False)
    log.info("wrote %s (%d rows)", out_csv, len(df))

    summary = {
        "n_images": int(len(df)),
        "n_surviving": int(df["dup_keep"].sum()),
        "n_classes": int(cmap["num_classes"]),
        "n_diseases": int(cmap["num_diseases"]),
        "n_crops": int(df["plant"].nunique()),
        "n_train_eligible": int(df["train_eligible"].sum()),
        "split_counts": df.loc[df["dup_keep"], "split"].value_counts().to_dict(),
        "dedup": dedup_summary,
        "manifest": str(out_csv),
        "class_map": str(class_map_path),
    }
    return summary


def load_manifest(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise ManifestError(f"manifest not found: {p}")
    df = pd.read_csv(p)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ManifestError(f"manifest is missing columns: {missing}")
    return df
