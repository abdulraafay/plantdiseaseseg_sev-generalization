"""Near-duplicate detection with perceptual hashes (dHash) + pixel confirmation.

PlantSeg is web-scraped and, as we verified, it **reuses the same photograph
under several crop-disease labels** (with different masks). So a dHash collision
alone is not enough: a 9x8 dHash has only 64 bits and collides for merely
similar photos.

Two-stage policy:

1. *Candidate* duplicates = identical dHash (Hamming distance 0).
2. *Confirmed* duplicates = native-resolution pixel MAD <= ``max_image_mad``.

Confirmed same-photo clusters are collapsed to one representative. This both
removes genuine duplicates and resolves the reused-image cases (one image
cannot carry two contradictory targets, and a copy must not straddle a fold
boundary). Genuine photos that merely hash alike are kept.

Clusters are also *reported*; the split builder must keep a cluster on one side
of every boundary.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DEFAULT_HASH_SIZE = 8
DEFAULT_MAX_DISTANCE = 6
DEFAULT_MAX_IMAGE_MAD = 1.0


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------

def dhash(image: Image.Image, hash_size: int = DEFAULT_HASH_SIZE) -> int:
    """64-bit difference hash of a PIL image."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()          # 64 booleans
    packed = np.packbits(bits)                            # 8 bytes
    return int.from_bytes(packed.tobytes(), "big")


def compute_hashes(image_paths: list[str | Path], workers: int = 8,
                   hash_size: int = DEFAULT_HASH_SIZE) -> np.ndarray:
    """Compute a uint64 dHash per image (order preserved)."""
    paths = [Path(p) for p in image_paths]

    def one(p: Path) -> int:
        with Image.open(p) as im:
            return dhash(im, hash_size)

    out = np.empty(len(paths), dtype=np.uint64)
    if paths:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, h in enumerate(ex.map(one, paths)):
                out[i] = np.uint64(h)
    return out


def _popcount(x: np.ndarray) -> np.ndarray:
    fn = getattr(np, "bitwise_count", None)
    if fn is not None:                     # numpy >= 2.0
        return fn(x)
    with np.errstate(over="ignore"):       # SWAR fallback
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two uint64 hash arrays."""
    return _popcount(np.bitwise_xor(a[:, None], b[None, :]))


def cluster_hashes(hashes: np.ndarray, max_distance: int = DEFAULT_MAX_DISTANCE,
                   chunk: int = 512) -> np.ndarray:
    """Union-find clustering of hashes within ``max_distance`` Hamming distance."""
    n = int(len(hashes))
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        dist = hamming(hashes[start:stop], hashes)
        rows, cols = np.nonzero(dist <= max_distance)
        for a, b in zip(rows.tolist(), cols.tolist()):
            ia, ib = start + a, b
            if ia < ib:
                union(ia, ib)

    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    _, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int64)


def exact_clusters(hashes: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Clusters of identical hashes (Hamming distance 0) -- candidate duplicates."""
    return cluster_hashes(hashes, max_distance=0, chunk=chunk)


# ---------------------------------------------------------------------------
# pixel confirmation and collapsing
# ---------------------------------------------------------------------------

def image_signature(image_path: str | Path) -> np.ndarray:
    """Native-resolution grayscale signature used to confirm duplicates."""
    with Image.open(image_path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def image_mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two signatures (0..255).

    If the shapes differ, ``b`` is resized to ``a`` first.
    """
    if a.shape != b.shape:
        b = np.asarray(
            Image.fromarray(b.astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.BILINEAR),
            dtype=np.float32,
        )
    return float(np.abs(a - b).mean())


_SPLIT_PREFERENCE = {"train": 0, "val": 1, "test": 2}


def collapse_duplicates(df: pd.DataFrame, data_root: str | Path,
                        clusters: np.ndarray, max_image_mad: float = DEFAULT_MAX_IMAGE_MAD,
                        ) -> tuple[np.ndarray, dict]:
    """Decide which images to keep, per the frozen duplicate policy.

    Confirmation -- order-independent *diameter* test: a dHash-identical group is
    a duplicate cluster iff *every* pair of its members has native-resolution
    pixel MAD <= ``max_image_mad``. This makes the outcome independent of which
    image happens to be "first".

    Treatment:
      * single-label (same crop and disease)        -> keep 1 representative
      * multi-label, same crop (disease ambiguous)  -> keep 1 representative
      * multi-label, cross crop (crop ambiguous)    -> drop every member
      * not confirmed                               -> keep every member

    The representative is the copy in the official Training split if present,
    else Validation, else Test; ties break on ascending filename. Because the
    surviving label is unambiguous in the first two cases, this choice only
    decides which split the image lands in -- never its crop/disease label.

    Returns ``(keep_mask, cluster_ids, stats)`` where ``cluster_ids`` holds the
    confirmed-cluster id for each image (-1 if not part of a confirmed cluster).
    """
    root = Path(data_root)
    df = df.reset_index(drop=True)
    keep = np.ones(len(df), dtype=bool)
    clusters = np.asarray(clusters)
    cluster_ids = np.full(len(df), -1, dtype=np.int64)
    next_cluster_id = 0

    stats = {
        "n_candidate_clusters": 0,
        "n_confirmed_clusters": 0,
        "n_single_label_clusters": 0,
        "n_multi_same_crop_clusters": 0,
        "n_multi_cross_crop_clusters": 0,
        "n_not_confirmed_clusters": 0,
        "n_dropped_duplicates": 0,
        "n_dropped_single_label": 0,
        "n_dropped_multi_same_crop": 0,
        "n_dropped_multi_cross_crop": 0,
        "n_dropped_cross_split": 0,
        "n_dropped_cross_crop": 0,
        "max_image_mad": float(max_image_mad),
    }

    for _, idx in pd.Series(np.arange(len(df))).groupby(pd.Series(clusters)):
        members = [int(i) for i in idx.tolist()]
        if len(members) < 2:
            continue
        stats["n_candidate_clusters"] += 1

        sigs = {i: image_signature(root / df.at[i, "image_path"]) for i in members}
        diameter = max(image_mad(sigs[i], sigs[j]) for i, j in combinations(members, 2))
        if diameter > max_image_mad:
            stats["n_not_confirmed_clusters"] += 1
            continue
        stats["n_confirmed_clusters"] += 1
        for i in members:
            cluster_ids[i] = next_cluster_id
        next_cluster_id += 1

        labels = {(str(df.at[i, "plant"]), str(df.at[i, "disease"])) for i in members}
        crops = {str(df.at[i, "plant"]) for i in members}
        spans_splits = len({str(df.at[i, "split"]) for i in members}) > 1
        spans_crops = len(crops) > 1

        if len(labels) > 1 and spans_crops:
            stats["n_multi_cross_crop_clusters"] += 1
            drop = members
            stats["n_dropped_multi_cross_crop"] += len(members)
        else:
            if len(labels) == 1:
                stats["n_single_label_clusters"] += 1
                stats["n_dropped_single_label"] += len(members) - 1
            else:
                stats["n_multi_same_crop_clusters"] += 1
                stats["n_dropped_multi_same_crop"] += len(members) - 1
            order = sorted(members,
                           key=lambda i: (_SPLIT_PREFERENCE.get(str(df.at[i, "split"]), 9),
                                          str(df.at[i, "name"])))
            drop = order[1:]

        for i in drop:
            keep[i] = False
            stats["n_dropped_duplicates"] += 1
            if spans_splits:
                stats["n_dropped_cross_split"] += 1
            if spans_crops:
                stats["n_dropped_cross_crop"] += 1

    return keep, cluster_ids, stats


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarise_clusters(df: pd.DataFrame, clusters: np.ndarray) -> dict:
    """Report cluster statistics, including cross-boundary risks."""
    d = df.copy()
    d["cluster_id"] = np.asarray(clusters)
    sizes = d.groupby("cluster_id").size()
    agg = d.groupby("cluster_id").agg(n_splits=("split", "nunique"),
                                      n_crops=("plant", "nunique"),
                                      size=("name", "size"))
    return {
        "n_images": int(len(d)),
        "n_clusters": int(sizes.size),
        "n_multi_image_clusters": int((sizes > 1).sum()),
        "n_images_in_multi_image_clusters": int(sizes[sizes > 1].sum()),
        "n_cross_split_clusters": int((agg["n_splits"] > 1).sum()),
        "n_cross_crop_clusters": int((agg["n_crops"] > 1).sum()),
    }


def cross_boundary_clusters(df: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """Clusters whose members span more than one split or more than one crop."""
    d = df.copy()
    d["cluster_id"] = np.asarray(clusters)
    agg = d.groupby("cluster_id").agg(n_splits=("split", "nunique"),
                                      n_crops=("plant", "nunique"),
                                      size=("name", "size"))
    risky = agg[(agg["n_splits"] > 1) | (agg["n_crops"] > 1)]
    return risky.sort_values(["n_crops", "n_splits", "size"], ascending=False)
