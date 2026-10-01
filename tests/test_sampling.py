from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plantseg_xfer.data.classmap import load_class_map, remap_lut
from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.data.sampling import (class_counts, image_class_weights,
                                         make_balanced_sampler, pixel_class_counts,
                                         pixel_class_weights, sample_weights)

MIN = 2


@pytest.fixture
def built(synth_dataset, tmp_path):
    out = tmp_path / "manifest.csv"
    cmap = tmp_path / "class_map.json"
    build_manifest(synth_dataset, out, cmap, min_images=MIN)
    return load_manifest(out), Path(synth_dataset), cmap


def test_class_counts_ignore_ineligible(built):
    df, _, _ = built
    counts = class_counts(df, num_classes=5)
    assert counts.sum() == int((df["dup_keep"] & df["train_eligible"]).sum())
    assert counts[0] == 0                              # background is not an image class


def test_image_weights_are_mean_one(built):
    df, _, _ = built
    weights = image_class_weights(df, num_classes=5)
    present = weights > 0
    assert present.any()
    assert abs(float(weights[present].mean()) - 1.0) < 1e-5


def test_sample_weights_zero_for_ineligible(built):
    df, _, _ = built
    weights = sample_weights(df, num_classes=5)
    eligible = (df["dup_keep"] & df["train_eligible"]).to_numpy()
    assert np.all(weights[~eligible] == 0.0)
    assert (weights[eligible] > 0).all()


def test_sampler_draws_only_trainable_images(built):
    df, _, _ = built
    sampler = make_balanced_sampler(df, num_classes=5, num_samples=50, seed=0)
    eligible = np.flatnonzero((df["dup_keep"] & df["train_eligible"]).to_numpy())
    drawn = list(iter(sampler))
    assert len(drawn) == 50
    assert set(drawn).issubset(set(eligible.tolist()))


def test_pixel_weights_include_background(built):
    df, root, cmap = built
    lut = remap_lut(load_class_map(cmap))
    counts = pixel_class_counts(df, root, lut, num_classes=5)
    assert counts.sum() > 0
    assert counts[0] > 0                               # background pixels exist
    weights = pixel_class_weights(df, root, lut, num_classes=5)
    assert float(weights[0]) > 0.0                     # so background must be learnable


def test_pixel_class_counts_match_a_naive_count(built):
    """The bincount rewrite must be a pure speed-up.

    It replaced a per-mask ``np.unique(..., return_counts=True)`` loop that sorted
    every mask just to count it. If this test ever fails, the loss weights -- and
    therefore every trained model -- have silently changed.
    """
    from PIL import Image

    df, root, cmap = built
    lut = np.asarray(remap_lut(load_class_map(cmap)))
    n = 5
    got = pixel_class_counts(df, root, lut, num_classes=n)

    rows = df[df["dup_keep"] & df["train_eligible"]]
    expected = np.zeros(n, dtype=np.int64)
    for _, row in rows.iterrows():
        mask = np.asarray(Image.open(root / str(row["mask_path"])))
        remapped = lut[mask]
        values, freq = np.unique(remapped, return_counts=True)
        for value, count in zip(values, freq):
            value = int(value)
            if 0 <= value < n:
                expected[value] += int(count)
    assert np.array_equal(got, expected)


def test_class_count_cache_is_written_then_reused(built, tmp_path, monkeypatch):
    """The cache exists to avoid re-reading ~6k mask PNGs (153 ms each, cold).
    It must return identical counts and must not write a second entry."""
    from plantseg_xfer.data import sampling

    df, root, cmap = built
    lut = np.asarray(remap_lut(load_class_map(cmap)))
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(sampling, "CACHE_DIR", cache_dir)

    first = sampling.pixel_class_counts(df, root, lut, num_classes=5)
    assert len(list(cache_dir.glob("*.npy"))) == 1

    second = sampling.pixel_class_counts(df, root, lut, num_classes=5)
    assert np.array_equal(first, second)
    assert len(list(cache_dir.glob("*.npy"))) == 1, "second call must reuse the entry"


def test_corrupt_cache_entry_falls_back_to_recomputing(built, tmp_path, monkeypatch):
    """A bad cache must never be fatal -- it is derived data."""
    from plantseg_xfer.data import sampling

    df, root, cmap = built
    lut = np.asarray(remap_lut(load_class_map(cmap)))
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(sampling, "CACHE_DIR", cache_dir)

    good = sampling.pixel_class_counts(df, root, lut, num_classes=5)
    for f in cache_dir.glob("*.npy"):
        f.write_bytes(b"not a numpy file")

    again = sampling.pixel_class_counts(df, root, lut, num_classes=5)
    assert np.array_equal(good, again)


def test_cache_key_depends_on_the_mask_set(built, tmp_path, monkeypatch):
    """Different training sets must not share a cache entry."""
    from plantseg_xfer.data import sampling

    df, root, cmap = built
    lut = np.asarray(remap_lut(load_class_map(cmap)))
    monkeypatch.setattr(sampling, "CACHE_DIR", tmp_path / "cache")

    k_all = sampling._cache_key(df["mask_path"].tolist(), 5, lut, None, 0)
    k_some = sampling._cache_key(df["mask_path"].tolist()[:-1], 5, lut, None, 0)
    assert k_all != k_some
