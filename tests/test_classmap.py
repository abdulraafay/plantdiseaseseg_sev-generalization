from __future__ import annotations

import numpy as np

from plantseg_xfer.data.classmap import (IGNORE_INDEX, build_class_map,
                                         remap_lut, save_class_map, load_class_map)
from plantseg_xfer.data.metadata import load_metadata

MIN_IMAGES = 2


def _df(synth_dataset):
    return load_metadata(synth_dataset / "Metadata.csv", synth_dataset)


def test_class_map_selection_and_ids(synth_dataset):
    cmap = build_class_map(_df(synth_dataset), min_images=MIN_IMAGES)

    assert cmap["num_diseases"] == 4
    assert cmap["num_classes"] == 5                 # + background
    assert cmap["background_id"] == 0
    assert cmap["ignore_index"] == IGNORE_INDEX

    # deterministic order: sorted by (plant, disease)
    assert [(c["plant"], c["disease"]) for c in cmap["classes"]] == [
        ("Alpha", "alpha rot"), ("Alpha", "alpha rust"),
        ("Beta", "beta spot"), ("Gamma", "gamma blight"),
    ]
    assert [c["class_id"] for c in cmap["classes"]] == [1, 2, 3, 4]
    # mask value == index + 1
    assert [c["mask_value"] for c in cmap["classes"]] == [1, 2, 3, 5]

    # the below-floor disease is excluded, with its count recorded
    assert [(e["plant"], e["disease"], e["num_images"]) for e in cmap["excluded"]] == [
        ("Beta", "beta wilt", 1)
    ]


def test_remap_lut(synth_dataset):
    cmap = build_class_map(_df(synth_dataset), min_images=MIN_IMAGES)
    lut = remap_lut(cmap)

    assert lut.dtype == np.uint8
    assert lut[0] == 0                                # background stays background
    assert lut[1] == 1 and lut[2] == 2 and lut[3] == 3 and lut[5] == 4
    assert lut[4] == IGNORE_INDEX                     # beta wilt -> ignored
    assert lut[IGNORE_INDEX] == IGNORE_INDEX          # sentinel is not a class
    assert lut[200] == IGNORE_INDEX                   # unused value -> ignored


def test_class_map_is_deterministic(synth_dataset):
    df = _df(synth_dataset)
    assert build_class_map(df, 2) == build_class_map(df, 2)


def test_class_map_roundtrip(synth_dataset, tmp_path):
    cmap = build_class_map(_df(synth_dataset), min_images=MIN_IMAGES)
    p = tmp_path / "class_map.json"
    save_class_map(cmap, p)
    assert load_class_map(p) == cmap
