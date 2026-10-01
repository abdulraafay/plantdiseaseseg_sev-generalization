"""Evaluation: closed-set confusion, name-free foreground, and severity pairs.

Ground truth comes in two forms on purpose:

* closed-set metrics remap the raw mask through the class-map lookup and ignore
  the sentinel (255);
* foreground and severity metrics use the *raw* mask (any non-zero label is
  disease), so they also work on held-out crops whose disease classes are not in
  the head.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.classmap import apply_lut
from ..metrics.bootstrap import bootstrap_ci
from ..metrics.confusion import BinaryConfusion, ConfusionMatrix
from ..metrics.segmentation import summarize_classes
from ..metrics.severity import severity_metrics


@dataclass
class EvalResult:
    num_classes: int
    confusion: ConfusionMatrix
    binary: BinaryConfusion
    names: list[str] = field(default_factory=list)
    plants: list[str] = field(default_factory=list)
    diseases: list[str] = field(default_factory=list)
    pred_sev: list[float] = field(default_factory=list)
    gt_sev: list[float] = field(default_factory=list)

    @property
    def n_images(self) -> int:
        return len(self.names)


@torch.no_grad()
def evaluate(model, loader, device: str, num_classes: int, lut,
             ignore_index: int = 255, max_batches: int | None = None) -> EvalResult:
    was_training = model.training
    model.eval()
    confusion = ConfusionMatrix(num_classes, ignore_index)
    binary = BinaryConfusion()
    result = EvalResult(num_classes=num_classes, confusion=confusion, binary=binary)

    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images = batch["image"].to(device)
        raw = batch["mask"].numpy()                      # [B,H,W] raw labels
        pred = model(images).argmax(1).cpu().numpy()     # [B,H,W] class ids
        for b in range(pred.shape[0]):
            p, r = pred[b], raw[b]
            confusion.update(p, apply_lut(r, lut))
            binary.update(p != 0, r != 0)
            result.pred_sev.append(float((p != 0).mean()))
            result.gt_sev.append(float((r != 0).mean()))
            result.names.append(str(batch["name"][b]))
            result.plants.append(str(batch["plant"][b]))
            result.diseases.append(str(batch["disease"][b]))

    if was_training:
        model.train()
    return result


def severity_by_group(result: EvalResult) -> dict:
    """Severity error per crop and per disease.

    MAE is not scale-free: a class with 55% mean severity has far more absolute
    error available to it than one at 5%, so raw MAE ranks classes by how much
    disease they carry rather than by how well we estimate it. We therefore also
    report ``mae_norm`` = MAE / mean GT, which is the fair way to compare classes.
    """
    out: dict = {}
    for attr, label in (("plants", "crop"), ("diseases", "disease")):
        groups: dict[str, list[tuple[float, float]]] = {}
        for name, g, p in zip(getattr(result, attr), result.gt_sev, result.pred_sev):
            groups.setdefault(str(name), []).append((float(g), float(p)))
        rows = []
        for name, pairs in sorted(groups.items()):
            gt = np.asarray([g for g, _ in pairs], dtype=np.float64)
            pr = np.asarray([p for _, p in pairs], dtype=np.float64)
            mae = float(np.abs(gt - pr).mean())
            mean_gt = float(gt.mean())
            rows.append({
                "name": name,
                "n": len(pairs),
                "mae": round(mae, 6),
                "mae_norm": round(mae / mean_gt, 6) if mean_gt > 1e-6 else None,
                "mean_gt": round(mean_gt, 6),
                "mean_pred": round(float(pr.mean()), 6),
                "bias": round(float(pr.mean() - gt.mean()), 6),
            })
        out[label] = rows
    return out


def summarize(result: EvalResult, bootstrap_n: int = 0, seed: int = 0) -> dict:
    """Flatten an :class:`EvalResult` into a JSON-able metrics dict."""
    classes = summarize_classes(result.confusion.aggregate())
    foreground = result.binary.metrics()
    pred = np.asarray(result.pred_sev, dtype=np.float64)
    gt = np.asarray(result.gt_sev, dtype=np.float64)
    severity = severity_metrics(pred, gt)

    out = {
        "n_images": result.n_images,
        "num_classes": result.num_classes,
        "miou": classes["miou"],
        "mdice": classes["mdice"],
        "macc": classes["macc"],
        "aacc": classes["aacc"],
        "n_classes_present": classes["n_classes_present"],
        "foreground_iou": foreground["foreground_iou"],
        "foreground_dice": foreground["foreground_dice"],
        "foreground_precision": foreground["foreground_precision"],
        "foreground_recall": foreground["foreground_recall"],
        "mae": severity["mae"],
        "r2": severity["r2"],
        "bias": severity["bias"],
    }

    # Per-class and per-group detail. Both were already computed above and then
    # discarded; keeping them makes per-disease tables -- and an IoU-versus-
    # training-size curve -- possible without re-running inference.
    out["per_class"] = {
        "iou": classes["per_class_iou"],
        "dice": classes["per_class_dice"],
        "recall": classes["per_class_recall"],
        "pixels": classes["class_pixels"],
    }
    out["per_group"] = severity_by_group(result)

    n = result.n_images
    if bootstrap_n and n:
        b = result.binary
        c = result.confusion
        out["foreground_dice_ci"] = bootstrap_ci(
            n, lambda idx: b.metrics(idx)["foreground_dice"], n_boot=bootstrap_n, seed=seed)
        out["miou_ci"] = bootstrap_ci(
            n, lambda idx: summarize_classes(c.aggregate(idx))["miou"], n_boot=bootstrap_n, seed=seed)
        out["mae_ci"] = bootstrap_ci(
            n, lambda idx: severity_metrics(pred, gt, idx)["mae"], n_boot=bootstrap_n, seed=seed)
    return out
