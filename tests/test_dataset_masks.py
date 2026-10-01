from __future__ import annotations

import numpy as np
import pytest
import torch

from plantseg_xfer.data.classmap import (IGNORE_INDEX, apply_lut, load_class_map,
                                         remap_lut)
from plantseg_xfer.data.dataset import SegDataset
from plantseg_xfer.data.manifest import build_manifest, load_manifest
from plantseg_xfer.data.transforms import SegTransform

MIN = 2
# the synthetic fixture images are 32x24 (W x H)
SIZE = (24, 32)


@pytest.fixture
def built(synth_dataset, tmp_path):
    out = tmp_path / "manifest.csv"
    cmap = tmp_path / "class_map.json"
    build_manifest(synth_dataset, out, cmap, min_images=MIN)
    return load_manifest(out), synth_dataset, cmap


def test_dataset_returns_raw_label_map(built):
    df, root, _ = built
    ds = SegDataset(df, root, transform=SegTransform("A0", image_size=SIZE))
    item = ds[0]
    assert item["image"].shape[0] == 3
    assert item["image"].dtype == torch.float32
    assert item["mask"].dtype == torch.int64
    assert set(torch.unique(item["mask"]).tolist()) <= set(range(116))   # raw labels


def test_lut_maps_raw_labels_to_class_ids_and_ignore(built):
    df, root, cmap = built
    lut = remap_lut(load_class_map(cmap))
    ds = SegDataset(df, root, transform=SegTransform("A0", image_size=SIZE))
    for i in range(len(ds)):
        item = ds[i]
        raw = item["mask"].numpy()
        remapped = apply_lut(raw, lut)

        if (raw == 0).any():
            assert set(remapped[raw == 0].tolist()) == {0}      # background stays 0

        disease = raw[raw != 0]
        if disease.size:
            expected = item["class_id"] if item["class_id"] != IGNORE_INDEX else IGNORE_INDEX
            assert set(remapped[raw != 0].tolist()) == {expected}


def test_dataset_severity_matches_raw_mask(built):
    df, root, _ = built
    ds = SegDataset(df, root, transform=SegTransform("A0", image_size=SIZE))
    for i in range(len(ds)):
        item = ds[i]
        raw = item["mask"].numpy()
        assert abs(float((raw != 0).mean()) - item["severity_gt"]) < 1e-9


def test_transform_is_deterministic_per_item_and_seed(built):
    df, root, _ = built
    t = SegTransform("A2", image_size=SIZE)
    a = SegDataset(df, root, transform=t, seed=0)[0]["image"]
    b = SegDataset(df, root, transform=t, seed=0)[0]["image"]
    c = SegDataset(df, root, transform=t, seed=1)[0]["image"]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_dataset_subset_paths_are_ordered(built):
    df, root, _ = built
    paths = df["image_path"].tolist()[:3]
    ds = SegDataset(df, root, paths=paths)
    assert len(ds) == 3
    names = df.set_index("image_path").loc[paths, "name"].tolist()
    assert [ds[i]["name"] for i in range(3)] == names
