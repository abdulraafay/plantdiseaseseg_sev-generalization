from __future__ import annotations

import numpy as np
from PIL import Image

from plantseg_xfer.data.dedup import (_popcount, cluster_hashes, collapse_duplicates,
                                      compute_hashes, dhash, exact_clusters, hamming)

RNG = np.random.default_rng(7)


def _img(seed: int, size: int = 64) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray((rng.random((size, size, 3)) * 255).astype(np.uint8))


def test_dhash_identical_images_match():
    a = _img(0)
    assert dhash(a) == dhash(a.copy())


def test_dhash_different_images_differ():
    d = hamming(np.array([dhash(_img(0))], dtype=np.uint64),
                np.array([dhash(_img(1))], dtype=np.uint64))
    assert int(d[0, 0]) > 6                          # comfortably beyond the threshold


def test_popcount_matches_python():
    xs = RNG.integers(0, 2**63, size=64, dtype=np.uint64)
    got = _popcount(xs)
    want = np.array([bin(int(x)).count("1") for x in xs])
    assert np.array_equal(got.astype(int), want)


def test_hamming_properties():
    h = np.array([dhash(_img(i)) for i in range(5)], dtype=np.uint64)
    m = hamming(h, h)
    assert np.array_equal(m, m.T)                    # symmetric
    assert np.all(np.diag(m) == 0)                   # zero self-distance


def test_cluster_hashes_groups_duplicates():
    a = _img(10)
    b = _img(11)
    hashes = np.array([dhash(a), dhash(a.copy()), dhash(b)], dtype=np.uint64)
    clusters = cluster_hashes(hashes, max_distance=6)
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]
    assert len(set(clusters.tolist())) == 2


def test_compute_hashes_preserves_order(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        _img(i).save(p)
        paths.append(p)
    got = compute_hashes(paths, workers=2)
    assert list(got) == [np.uint64(dhash(_img(i))) for i in range(3)]


def _cluster_setup(tmp_path, specs):
    """specs: (name, image, split, plant, disease). Returns (df, clusters)."""
    import pandas as pd

    rows = []
    for name, im, split, plant, disease in specs:
        im.save(tmp_path / name, quality=100)
        mask_name = name.replace(".jpg", ".png")
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(tmp_path / mask_name)
        rows.append({"image_path": name, "mask_path": mask_name, "name": name,
                     "split": split, "plant": plant, "disease": disease})
    df = pd.DataFrame(rows)
    hashes = compute_hashes([tmp_path / s[0] for s in specs], workers=2)
    return df, exact_clusters(hashes)


def test_collapse_single_label_keeps_training_representative(tmp_path):
    a = _img(20)
    df, cl = _cluster_setup(tmp_path, [
        ("a_train.jpg", a, "train", "Apple", "rot"),
        ("a_test.jpg", a.copy(), "test", "Apple", "rot"),
    ])
    keep, _, stats = collapse_duplicates(df, tmp_path, cl, max_image_mad=1.0)
    assert stats["n_single_label_clusters"] == 1
    assert stats["n_dropped_duplicates"] == 1
    assert bool(keep[0]) and not bool(keep[1])          # training copy kept


def test_collapse_same_crop_multi_label_keeps_one(tmp_path):
    a = _img(21)
    df, cl = _cluster_setup(tmp_path, [
        ("x1.jpg", a, "train", "Apple", "rot"),
        ("x2.jpg", a.copy(), "train", "Apple", "scab"),  # same crop, different disease
    ])
    keep, _, stats = collapse_duplicates(df, tmp_path, cl, max_image_mad=1.0)
    assert stats["n_multi_same_crop_clusters"] == 1
    assert int(keep.sum()) == 1


def test_collapse_cross_crop_multi_label_drops_all(tmp_path):
    a = _img(22)
    df, cl = _cluster_setup(tmp_path, [
        ("y1.jpg", a, "train", "Apple", "rot"),
        ("y2.jpg", a.copy(), "test", "Grape", "black rot"),   # different crop
    ])
    keep, _, stats = collapse_duplicates(df, tmp_path, cl, max_image_mad=1.0)
    assert stats["n_multi_cross_crop_clusters"] == 1
    assert stats["n_dropped_duplicates"] == 2
    assert int(keep.sum()) == 0


def test_collapse_different_photos_are_kept(tmp_path):
    df, cl = _cluster_setup(tmp_path, [
        ("p1.jpg", _img(30), "train", "Apple", "rot"),
        ("p2.jpg", _img(31), "test", "Apple", "rot"),
    ])
    keep, _, stats = collapse_duplicates(df, tmp_path, cl, max_image_mad=1.0)
    assert stats["n_confirmed_clusters"] == 0
    assert int(keep.sum()) == 2
