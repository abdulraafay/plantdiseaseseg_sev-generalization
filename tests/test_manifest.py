from __future__ import annotations

import numpy as np

from plantseg_xfer.data.classmap import IGNORE_INDEX
from plantseg_xfer.data.manifest import MANIFEST_COLUMNS, build_manifest, load_manifest
from plantseg_xfer.data.metadata import read_mask

MIN_IMAGES = 2


def _build(synth_dataset, tmp_path, **kw):
    out = tmp_path / "manifest.csv"
    cmap = tmp_path / "class_map.json"
    summary = build_manifest(synth_dataset, out, cmap, min_images=MIN_IMAGES, **kw)
    return load_manifest(out), summary


def test_manifest_shape_and_paths(synth_dataset, tmp_path):
    df, summary = _build(synth_dataset, tmp_path)
    assert len(df) == 11
    assert set(MANIFEST_COLUMNS).issubset(df.columns)
    assert summary["n_classes"] == 5
    for _, r in df.iterrows():
        assert (synth_dataset / r["image_path"]).exists()
        assert (synth_dataset / r["mask_path"]).exists()


def test_manifest_labels(synth_dataset, tmp_path):
    df, _ = _build(synth_dataset, tmp_path)

    # mask_value = index + 1
    assert all(int(r["mask_value"]) == int(r["index"]) + 1 for _, r in df.iterrows())

    # class ids
    expected = {"alpha rot": 1, "alpha rust": 2, "beta spot": 3, "gamma blight": 4}
    for _, r in df.iterrows():
        if r["disease"] in expected:
            assert int(r["class_id"]) == expected[r["disease"]]
            # eligible only if the image survived deduplication
            assert bool(r["train_eligible"]) == bool(r["dup_keep"])
        else:
            assert int(r["class_id"]) == IGNORE_INDEX
            assert bool(r["train_eligible"]) is False


def test_manifest_severity_matches_masks(synth_dataset, tmp_path):
    df, _ = _build(synth_dataset, tmp_path)
    for _, r in df.iterrows():
        mask = read_mask(synth_dataset, r["mask_path"])
        assert abs(float(r["severity_gt"]) - float((mask != 0).mean())) < 1e-9


def test_manifest_dedup_clusters_duplicate(synth_dataset, tmp_path):
    df, summary = _build(synth_dataset, tmp_path, dedup=True)
    dup = df[df["name"].isin(["alpha_rot_0.jpg", "alpha_rot_1.jpg"])]
    assert len(dup) == 2
    assert dup["cluster_id"].nunique() == 1          # identical images clustered
    assert dup["exact_cluster_id"].nunique() == 1
    assert summary["dedup"]["n_multi_image_clusters"] >= 1

    # exactly one of the pair is dropped, and the Training member is kept
    assert int((~dup["dup_keep"]).sum()) == 1
    kept = dup[dup["dup_keep"]].iloc[0]
    assert kept["split"] == "train"
    assert summary["dedup"]["collapse"]["n_dropped_duplicates"] == 1


def test_manifest_surviving_count(synth_dataset, tmp_path):
    df, summary = _build(synth_dataset, tmp_path)
    assert summary["n_surviving"] == int(df["dup_keep"].sum())
    assert summary["n_surviving"] == len(df) - 1      # the one duplicate pair


def test_manifest_without_dedup(synth_dataset, tmp_path):
    df, _ = _build(synth_dataset, tmp_path, dedup=False)
    assert df["cluster_id"].nunique() == len(df)     # one cluster per image
    assert (df["phash"] == "-").all()
    assert df["dup_keep"].all()
    assert (df["dup_cluster_size"] == 1).all()
