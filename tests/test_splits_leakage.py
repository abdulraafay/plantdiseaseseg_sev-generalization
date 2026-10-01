"""Leakage invariants -- the most important tests in the repository."""
from __future__ import annotations

import pytest

from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.data.splits import (SplitDef, SplitError, all_splits,
                                       leave_disease_out_splits, loco_crops,
                                       loco_split, oracle_split, standard_split,
                                       validate_all, validate_split, write_splits,
                                       load_split)

MIN = 2


@pytest.fixture
def manifest(synth_dataset, tmp_path):
    out = tmp_path / "manifest.csv"
    cmap = tmp_path / "class_map.json"
    build_manifest(synth_dataset, out, cmap, min_images=MIN)
    return load_manifest(out)


def test_loco_crops_from_manifest(manifest):
    # Alpha has two diseases with >= 2 surviving images; Beta and Gamma do not
    assert loco_crops(manifest, min_images=MIN) == ["Alpha"]


def test_every_split_passes_validation(manifest):
    splits = all_splits(manifest, min_images=MIN)
    validate_all(manifest, splits)
    assert sum(s.name == "standard" for s in splits) == 1
    assert sum(s.name == "loco" for s in splits) == 1
    assert sum(s.name == "oracle" for s in splits) == 1
    assert sum(s.name == "leave_disease_out" for s in splits) == 4


def test_loco_test_is_the_whole_held_out_crop(manifest):
    sp = loco_split(manifest, "Alpha")
    expected = set(manifest.loc[manifest["dup_keep"] & (manifest["plant"] == "Alpha"), "image_path"])
    assert set(sp.test) == expected

    idx = manifest.set_index("image_path")
    used = set(idx.loc[sorted(set(sp.train) | set(sp.val)), "plant"])
    assert "Alpha" not in used                       # crop atomicity


def test_loco_val_comes_from_training_crops_only(manifest):
    sp = loco_split(manifest, "Alpha")
    idx = manifest.set_index("image_path")
    assert set(idx.loc[sorted(sp.val), "split"]) == {"val"}
    assert set(idx.loc[sorted(sp.train), "split"]) == {"train"}
    assert set(idx.loc[sorted(sp.val), "plant"]) <= set(idx.loc[sorted(sp.train), "plant"])
    assert not (set(idx.loc[sorted(sp.val), "plant"]) & set(idx.loc[sorted(sp.test), "plant"]))


def test_standard_split_follows_the_official_split(manifest):
    sp = standard_split(manifest)
    idx = manifest.set_index("image_path")
    for label, paths in (("train", sp.train), ("val", sp.val), ("test", sp.test)):
        if paths:
            assert set(idx.loc[sorted(paths), "split"]) == {label}


def test_oracle_trains_on_the_held_out_crop(manifest):
    sp = oracle_split(manifest, "Alpha")
    idx = manifest.set_index("image_path")
    assert "Alpha" in set(idx.loc[sorted(sp.train), "plant"])     # unlike LOCO
    assert set(idx.loc[sorted(sp.test), "split"]) == {"test"}


def test_leave_disease_out_holds_the_disease_out(manifest):
    for sp in leave_disease_out_splits(manifest, min_images=MIN):
        crop, disease = sp.meta["held_out_crop"], sp.meta["held_out_disease"]
        idx = manifest.set_index("image_path")
        used = idx.loc[sorted(set(sp.train) | set(sp.val))]
        assert not ((used["plant"] == crop) & (used["disease"] == disease)).any()
        expected = set(manifest.loc[manifest["dup_keep"] & (manifest["plant"] == crop)
                                     & (manifest["disease"] == disease), "image_path"])
        assert set(sp.test) == expected


def test_validation_catches_a_crop_leak(manifest):
    sp = loco_split(manifest, "Alpha")
    bad = SplitDef("loco", "Alpha", train=sp.train, val=sp.val, test=sp.test[:-1], meta=sp.meta)
    with pytest.raises(SplitError, match="not exactly the held-out crop"):
        validate_split(manifest, bad)


def test_validation_catches_train_test_overlap(manifest):
    sp = loco_split(manifest, "Alpha")
    bad = SplitDef("loco", "Alpha", train=sp.train + sp.test[:1], val=sp.val,
                   test=sp.test, meta=sp.meta)
    with pytest.raises(SplitError, match="overlap"):
        validate_split(manifest, bad)


def test_validation_catches_non_eligible_training_images(manifest):
    sp = standard_split(manifest)
    ineligible = manifest.loc[manifest["dup_keep"] & ~manifest["train_eligible"], "image_path"]
    if ineligible.empty:
        pytest.skip("fixture has no ineligible images")
    bad = SplitDef("standard", None, train=sp.train + [ineligible.iloc[0]], val=sp.val,
                   test=sp.test, meta=sp.meta)
    with pytest.raises(SplitError, match="not train-eligible"):
        validate_split(manifest, bad)


def test_write_splits_roundtrip(manifest, tmp_path):
    out = tmp_path / "splits"
    summary = write_splits(manifest, out, class_ids=[1, 2, 3, 4], min_images=MIN)
    assert summary["n_loco_folds"] == 1
    assert summary["n_leave_disease_out_folds"] == 4

    std = load_split(out / "standard.json")
    assert std["name"] == "standard"
    assert std["num_classes"] == 5                   # 4 classes + background
    assert set(std["counts"]) == {"train", "val", "test"}
    assert (out / "loco" / "fold_Alpha.json").exists()
    assert (out / "oracle" / "fold_Alpha.json").exists()
    assert len(list((out / "leave_disease_out").glob("*.json"))) == 4
