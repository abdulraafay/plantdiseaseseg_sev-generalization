"""Synthetic PlantSeg fixture: small, hermetic and fast.

Mirrors the real conventions exactly: 0 = background, disease = Index + 1,
Split in Training/Validation/Test, Mask ratio = fraction of nonzero pixels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

W, H = 32, 24
SPLIT_LABEL = {"train": "Training", "val": "Validation", "test": "Test"}

# plant, disease, index, n_images
DISEASES = [
    ("Alpha", "alpha rot", 0, 3),
    ("Alpha", "alpha rust", 1, 2),
    ("Beta", "beta spot", 2, 3),
    ("Beta", "beta wilt", 3, 1),
    ("Gamma", "gamma blight", 4, 2),
]


def _split_for(k: int, n: int) -> str:
    if n >= 3:
        if k == n - 1:
            return "test"
        if k == n - 2:
            return "val"
        return "train"
    if n == 2:
        return "train" if k == 0 else "test"
    return "train"


@pytest.fixture
def synth_dataset(tmp_path):
    root = tmp_path / "plantseg"
    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "annotations" / sp).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    rows = []
    first_alpha_rot: np.ndarray | None = None

    for plant, disease, index, n in DISEASES:
        for k in range(n):
            name = f"{disease.replace(' ', '_')}_{k}.jpg"
            label = name.replace(".jpg", ".png")
            sp = _split_for(k, n)

            # each image has its own content, except the one intended duplicate
            if disease == "alpha rot" and k == 1:
                img = first_alpha_rot.copy()
            else:
                img = (rng.random((H, W, 3)) * 255).astype(np.uint8)
                if disease == "alpha rot" and k == 0:
                    first_alpha_rot = img.copy()

            mask = np.zeros((H, W), dtype=np.uint8)
            mask[2:4, 3:5] = index + 1            # disease label = Index + 1

            Image.fromarray(img).save(root / "images" / sp / name, quality=100)
            Image.fromarray(mask).save(root / "annotations" / sp / label)

            rows.append({
                "Name": name, "Index": index, "Plant": plant, "Disease": disease,
                "Resolution": f"{W}x{H}", "Label file": label,
                "Mask ratio": float((mask != 0).mean()),
                "URL": "http://example.com", "License": "CC-BY-NC",
                "Split": SPLIT_LABEL[sp],
            })

    pd.DataFrame(rows).to_csv(root / "Metadata.csv", index=False)
    return root
