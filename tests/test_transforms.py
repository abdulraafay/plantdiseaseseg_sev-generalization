from __future__ import annotations

import numpy as np
import pytest

from plantseg_xfer.data.transforms import SegTransform


def _img(h=40, w=60, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)


def _mask(h=40, w=60):
    m = np.zeros((h, w), dtype=np.uint8)
    m[5:10, 5:10] = 7
    m[20:25, 30:35] = 42
    return m


def test_a0_is_deterministic_and_shaped():
    t = SegTransform("A0", image_size=(32, 48), train=True)
    a = t(_img(), _mask(), rng=np.random.default_rng(1))
    b = t(_img(), _mask(), rng=np.random.default_rng(99))     # A0 ignores the rng
    assert np.array_equal(a["image"], b["image"])
    assert a["image"].shape == (32, 48, 3) and a["image"].dtype == np.float32
    assert a["mask"].shape == (32, 48) and a["mask"].dtype == np.uint8


def test_geometric_ops_never_invent_labels():
    t = SegTransform("A2", image_size=(32, 48), train=True)
    mask = _mask()
    original = set(np.unique(mask).tolist())
    for s in range(6):
        out = t(_img(seed=s), mask, rng=np.random.default_rng(s))
        assert set(np.unique(out["mask"]).tolist()) <= original


def test_normalisation_matches_mean_std():
    t = SegTransform("A0", image_size=(16, 16), train=True,
                     mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    out = t(np.full((10, 10, 3), 255, np.uint8), _mask(10, 10))
    assert np.allclose(out["image"], 1.0, atol=1e-5)


def test_test_time_never_augments():
    t = SegTransform("A2", image_size=(24, 24), train=False)
    assert t.rung == "A0"
    a = t(_img(), _mask(), rng=np.random.default_rng(1))
    b = t(_img(), _mask(), rng=np.random.default_rng(9))
    assert np.array_equal(a["image"], b["image"])
    assert np.array_equal(a["mask"], b["mask"])


def test_unimplemented_rungs_raise():
    for rung in ("A4", "A5"):
        with pytest.raises(NotImplementedError):
            SegTransform(rung, train=True)


def test_bad_rung_raises():
    with pytest.raises(ValueError):
        SegTransform("A9", train=True)


def test_mask_must_be_2d():
    t = SegTransform("A0", image_size=(8, 8))
    with pytest.raises(ValueError, match="2-D"):
        t(_img(8, 8), np.zeros((8, 8, 1), np.uint8))
