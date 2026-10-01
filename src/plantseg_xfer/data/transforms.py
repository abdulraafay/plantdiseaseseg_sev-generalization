"""Augmentation ladders (A0--A5) for segmentation.

Written explicitly with OpenCV so that mask interpolation is *always* NEAREST
and nothing is hidden inside a library default. Images are augmented; masks are
only ever resized/flipped, so label values are never corrupted.

Rungs
-----
A0  resize + normalise only (also the test-time transform)
A1  + geometric (flip, rot90, random scale/crop)
A2  + photometric (brightness/contrast, gamma, colour jitter, blur, noise)
A3  + strong policy (wider magnitudes + cutout)
A4  object-level (Copy-Paste / CutMix)      -- not implemented yet
A5  generative (LeafGAN-style)              -- not implemented yet
"""
from __future__ import annotations

import cv2
import numpy as np

AUG_RUNGS = ("A0", "A1", "A2", "A3", "A4", "A5")
IMPLEMENTED_RUNGS = ("A0", "A1", "A2", "A3")
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class SegTransform:
    """Callable ``(image, mask, rng) -> {"image": float32 HWC, "mask": uint8 HW}``."""

    def __init__(self, rung: str = "A2", image_size: tuple[int, int] = (512, 512),
                 mean=DEFAULT_MEAN, std=DEFAULT_STD, train: bool = True):
        if rung not in AUG_RUNGS:
            raise ValueError(f"rung must be one of {AUG_RUNGS}, got {rung!r}")
        if train and rung not in IMPLEMENTED_RUNGS:
            raise NotImplementedError(
                f"augmentation rung {rung} is not implemented yet "
                f"(implemented: {IMPLEMENTED_RUNGS})")
        self.rung = rung if train else "A0"          # never augment at test time
        self.h, self.w = int(image_size[0]), int(image_size[1])
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.train = bool(train)

    # -- geometry ----------------------------------------------------------
    def _geometric(self, image: np.ndarray, mask: np.ndarray, rng) -> tuple:
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:
            image, mask = image[::-1, :], mask[::-1, :]
        if rng.random() < 0.25:
            k = int(rng.integers(1, 4))
            image, mask = np.rot90(image, k), np.rot90(mask, k)
        lo, hi = (0.7, 1.0) if self.rung != "A3" else (0.5, 1.0)
        scale = float(rng.uniform(lo, hi))
        nh = max(8, int(image.shape[0] * scale))
        nw = max(8, int(image.shape[1] * scale))
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        pad_h, pad_w = max(0, self.h - nh), max(0, self.w - nw)
        if pad_h or pad_w:
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        y = int(rng.integers(0, image.shape[0] - self.h + 1))
        x = int(rng.integers(0, image.shape[1] - self.w + 1))
        return image[y:y + self.h, x:x + self.w], mask[y:y + self.h, x:x + self.w]

    # -- photometry --------------------------------------------------------
    def _photometric(self, image: np.ndarray, rng) -> np.ndarray:
        strong = self.rung == "A3"
        img = image.astype(np.float32)
        alpha = float(rng.uniform(0.7, 1.3) if strong else rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-35, 35) if strong else rng.uniform(-18, 18))
        img = img * alpha + beta
        gamma = float(rng.uniform(0.7, 1.3) if strong else rng.uniform(0.85, 1.15))
        img = 255.0 * np.power(np.clip(img, 0, 255) / 255.0, gamma)
        gain = rng.uniform(0.85, 1.15, size=3).astype(np.float32)
        img = img * gain.reshape(1, 1, 3)
        if rng.random() < (0.5 if strong else 0.3):
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=float(rng.uniform(0.5, 2.0)))
        if rng.random() < (0.5 if strong else 0.3):
            img = img + rng.normal(0.0, float(rng.uniform(2, 12 if strong else 8)), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _cutout(self, image: np.ndarray, rng) -> np.ndarray:
        h, w = image.shape[:2]
        out = image.copy()
        for _ in range(int(rng.integers(0, 4))):
            ch = int(rng.integers(max(2, h // 16), max(3, h // 4)))
            cw = int(rng.integers(max(2, w // 16), max(3, w // 4)))
            y = int(rng.integers(0, max(1, h - ch)))
            x = int(rng.integers(0, max(1, w - cw)))
            out[y:y + ch, x:x + cw] = 0
        return out

    # -- call --------------------------------------------------------------
    def __call__(self, image: np.ndarray, mask: np.ndarray, rng=None) -> dict:
        rng = rng if rng is not None else np.random.default_rng(0)
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {mask.shape}")

        if self.rung in ("A1", "A2", "A3"):
            image, mask = self._geometric(image, mask, rng)

        image = cv2.resize(image, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.w, self.h), interpolation=cv2.INTER_NEAREST)

        if self.rung in ("A2", "A3"):
            image = self._photometric(image, rng)
        if self.rung == "A3":
            image = self._cutout(image, rng)

        image = (image.astype(np.float32) / 255.0 - self.mean) / self.std
        return {"image": np.ascontiguousarray(image, dtype=np.float32),
                "mask": np.ascontiguousarray(mask, dtype=np.uint8)}


def build_transform(rung: str, image_size: tuple[int, int] = (512, 512),
                    mean=DEFAULT_MEAN, std=DEFAULT_STD, train: bool = True) -> SegTransform:
    return SegTransform(rung=rung, image_size=image_size, mean=mean, std=std, train=train)
