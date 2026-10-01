"""Segmentation dataset.

The dataset returns the **raw** label map (values 0..115). Remapping to the
study classes -- and therefore the ignore sentinel -- happens explicitly in
:func:`plantseg_xfer.data.classmap.apply_lut`, so the training and evaluation
paths can never disagree about what a pixel means:

* training uses ``apply_lut(mask)``  -> class ids with 255 = ignore
* foreground/severity use ``mask != 0`` on the raw map (all disease counts)
* closed-set metrics use ``apply_lut(mask)`` and ignore 255
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SegDataset(Dataset):
    def __init__(self, frame, data_root: str | Path, paths: list[str] | None = None,
                 transform=None, seed: int = 0):
        if paths is not None:
            order = {p: i for i, p in enumerate(paths)}
            frame = frame[frame["image_path"].isin(order)]
            frame = frame.assign(_order=frame["image_path"].map(order)).sort_values("_order")
            frame = frame.drop(columns="_order")
        self.frame = frame.reset_index(drop=True)
        self.root = Path(data_root)
        self.transform = transform
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict:
        row = self.frame.iloc[index]
        image_path = self.root / str(row["image_path"])
        mask_path = self.root / str(row["mask_path"])
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"missing {image_path} or {mask_path}")

        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path))
        if mask.ndim != 2:
            raise ValueError(f"mask is not single-channel: {mask_path} shape={mask.shape}")

        if self.transform is not None:
            rng = np.random.default_rng((self.seed, index))
            out = self.transform(image=image, mask=mask, rng=rng)
            image, mask = out["image"], out["mask"]

        image_t = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float()
        mask_t = torch.from_numpy(np.array(mask, copy=True)).long()

        return {
            "image": image_t,
            "mask": mask_t,
            "name": str(row["name"]),
            "plant": str(row["plant"]),
            "disease": str(row["disease"]),
            "severity_gt": float(row["severity_gt"]),
            "class_id": int(row["class_id"]),
            "train_eligible": bool(row["train_eligible"]),
            "dup_cluster_id": int(row["dup_cluster_id"]),
        }
