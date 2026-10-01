"""Class-balanced sampling and loss weights.

Classes are heavily imbalanced (Wheat and Tomato dominate), so training uses a
weighted sampler and/or weighted loss. Both are derived from the *surviving,
train-eligible* images only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from ..losses import IGNORE_INDEX, class_weights_from_counts
from ..paths import PROJECT_ROOT

# Derived-data cache (gitignored). A miss recomputes; nothing here can change a
# training result.
CACHE_DIR = PROJECT_ROOT / ".cache" / "class_counts"


def class_counts(frame, num_classes: int) -> np.ndarray:
    """**Images** per class id over surviving, eligible rows (not pixels)."""
    counts = np.zeros(num_classes, dtype=np.int64)
    rows = frame[frame["dup_keep"] & frame["train_eligible"]]
    ids, freq = np.unique(rows["class_id"].to_numpy(), return_counts=True)
    for cid, n in zip(ids, freq):
        cid = int(cid)
        if 0 <= cid < num_classes:
            counts[cid] = int(n)
    return counts


def image_class_weights(frame, num_classes: int, power: float = 1.0) -> torch.Tensor:
    """Image-level weights. **Not** for the loss -- use :func:`pixel_class_weights`."""
    return class_weights_from_counts(class_counts(frame, num_classes), num_classes, power=power)


def pixel_class_counts(frame, data_root, lut, num_classes: int,
                       max_images: int | None = None, seed: int = 0,
                       cache: bool = True) -> np.ndarray:
    """Per-**pixel** counts of the remapped classes (background included).

    This is what loss weights must be built from: image counts would give the
    background class a zero weight and the model would never learn it.

    Counting uses ``np.bincount`` rather than ``np.unique(..., return_counts=True)``.
    ``unique`` *sorts* every mask (~300k values) purely to count it, which made
    this single pass over the training masks take ~15 minutes per run. ``bincount``
    is one unsorted pass and yields identical counts, so the loss weights are
    unchanged.

    The remaining cost is *reading* the mask PNGs: 153 ms/mask cold from a network
    volume versus 2 ms warm -- a 76x page-cache swing, and ~900 s for a full cold
    pass. The result depends only on the mask set, so it is cached to disk and
    reused by every later run that trains on the same images (seeds, repeats).
    A cache failure is never fatal: it falls back to recomputing.
    """
    from PIL import Image

    rows = frame[frame["dup_keep"] & frame["train_eligible"]]
    if max_images is not None and len(rows) > max_images:
        rows = rows.sample(n=int(max_images), random_state=seed)
    mask_paths = rows["mask_path"].tolist()
    lut = np.asarray(lut)

    key = _cache_key(mask_paths, num_classes, lut, max_images, seed)
    if cache:
        hit = _cache_read(key)
        if hit is not None:
            return hit

    counts = np.zeros(num_classes, dtype=np.int64)
    root = Path(data_root)
    for mask_path in mask_paths:
        mask = np.asarray(Image.open(root / str(mask_path)))
        remapped = np.asarray(lut[mask]).ravel()
        # values >= num_classes are the ignore sentinel; bincount's result is
        # sliced so they are dropped exactly as the old in-range test did.
        counts += np.bincount(remapped, minlength=num_classes)[:num_classes]

    if cache:
        _cache_write(key, counts)
    return counts


# --- class-count cache ----------------------------------------------------
# Derived data only: a cache miss recomputes, a corrupt entry is ignored, and a
# failure to write is silent. Nothing here can change a training result.

def _cache_key(mask_paths, num_classes: int, lut: np.ndarray,
               max_images, seed) -> str:
    h = hashlib.sha256()
    h.update(f"n={num_classes}|max={max_images}|seed={seed}|".encode())
    h.update(np.ascontiguousarray(lut).tobytes())
    for p in sorted(str(p) for p in mask_paths):
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:32]


def _cache_read(key: str) -> np.ndarray | None:
    path = CACHE_DIR / f"class_counts_{key}.npy"
    try:
        return np.load(path) if path.exists() else None
    except Exception:
        return None


def _cache_write(key: str, counts: np.ndarray) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(CACHE_DIR / f"class_counts_{key}.npy", counts)
    except Exception:
        pass


def pixel_class_weights(frame, data_root, lut, num_classes: int, power: float = 1.0,
                        max_images: int | None = None, seed: int = 0,
                        max_ratio: float | None = None) -> torch.Tensor:
    """Loss weights from per-pixel frequencies (background included).

    ``max_ratio`` caps the rare/common weight ratio; see
    :func:`plantseg_xfer.losses.class_weights_from_counts` for why that matters.
    """
    counts = pixel_class_counts(frame, data_root, lut, num_classes,
                                max_images=max_images, seed=seed)
    return class_weights_from_counts(counts, num_classes, power=power,
                                     max_ratio=max_ratio)


def sample_weights(frame, num_classes: int, power: float = 1.0) -> np.ndarray:
    """Per-image sampling weight (0 for images that must not be trained on)."""
    counts = class_counts(frame, num_classes)
    inv = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    if present.any():
        inv[present] = (counts[present].sum() / counts[present]) ** power
    weights = np.zeros(len(frame), dtype=np.float64)
    ids = frame["class_id"].to_numpy()
    eligible = (frame["dup_keep"] & frame["train_eligible"]).to_numpy()
    for i in range(len(frame)):
        cid = int(ids[i])
        if eligible[i] and 0 <= cid < num_classes:
            weights[i] = inv[cid]
    return weights


def make_balanced_sampler(frame, num_classes: int, power: float = 1.0,
                          num_samples: int | None = None, seed: int = 0) -> WeightedRandomSampler:
    weights = sample_weights(frame, num_classes, power=power)
    usable = int((weights > 0).sum())
    if usable == 0:
        raise ValueError("no trainable images: check dup_keep / train_eligible")
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(num_samples or usable),
        replacement=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )
