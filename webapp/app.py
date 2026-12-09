#!/usr/bin/env python
"""PlantSeg inspection app.

For each image, three panels side by side:

    1. the original image
    2. the ground-truth disease mask overlaid
    3. the model's predicted mask overlaid

with per-image severity, foreground Dice and foreground IoU beside panel 3, and
the MAE / R2 / mIoU of the *current selection* shown globally above the list.

The selection mIoU follows the PlantSeg benchmark (Wei et al.): the mean
per-class IoU over every class whose union is non-zero, background included,
computed from a confusion matrix pooled over the whole selection. It is shown
for in-domain browsing only. Under crop or disease shift the held-out class has
ground truth but is never predicted, so a class-aware mIoU is degenerate by
construction -- there the class-agnostic foreground metrics are reported
instead.

Three modes:

    in-domain : E2  (DeepLabV3+ / R50)   standard split
    loco      : E6  (ConvNeXt-B)         leave-one-crop-out, 9 crops
    ldo       : E8  (DeepLabV3+ / R50)   leave-disease-out, 58 folds

The 14-crop LOCO checkpoints (E5) were lost, so LOCO is served by E6, which
covers 9 of the 14 crops.

Filter chain: mode -> plant -> disease -> image set (test, or train + test).

Predicted masks are produced by running inference on demand and cached under
``webapp/cache/``. Inference uses the Apple GPU (mps) when available, which is
roughly 0.1 s per image.

    uv run --with flask --with pillow --with segmentation-models-pytorch \
        python webapp/app.py
    # then open http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import json
import os
import secrets
import sys
import threading
from pathlib import Path

import numpy as np
from flask import (Flask, Response, jsonify, redirect, request, send_file,
                   session, url_for)
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plantseg_xfer.config import load_config                      # noqa: E402
from plantseg_xfer.data.classmap import apply_lut, load_class_map, remap_lut  # noqa: E402
from plantseg_xfer.data.dataset import SegDataset                 # noqa: E402
from plantseg_xfer.data.manifest import load_manifest             # noqa: E402
from plantseg_xfer.data.splits import load_split                   # noqa: E402
from plantseg_xfer.data.transforms import SegTransform            # noqa: E402
from plantseg_xfer.device import resolve_device                   # noqa: E402
from plantseg_xfer.engine.checkpoint import load_checkpoint       # noqa: E402
from plantseg_xfer.engine.train import split_file                 # noqa: E402
from plantseg_xfer.metrics.confusion import ConfusionMatrix            # noqa: E402
from plantseg_xfer.models.factory import build_model, encoder_preprocessing  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = ROOT / "plantseg"
RUNS = ROOT / "runs"
SPLITS = ROOT / "artifacts" / "splits"
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def _load_env_file(path: Path) -> None:
    """Populate os.environ from a simple KEY=VALUE file.

    Real environment variables win, so ``INSPECT_PASSWORD=... ./serve.sh`` still
    overrides the file. Keeps the secrets out of shell history and the repo.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_env_file(HERE / ".env")

GT_COLOUR = (0, 200, 255)      # cyan    — ground truth (never occurs in foliage)
PRED_COLOUR = (230, 0, 210)    # magenta — prediction (rusts/blights can be red-orange)
BOTH_COLOUR = (255, 215, 0)    # yellow  — both agree (true positives)
ALPHA = 0.45

MODES = {
    "in-domain": {"prefix": "E2_", "split": "standard",
                  "label": "In-domain (DeepLabV3+/R50)"},
    "loco": {"prefix": "E6_", "split": "loco",
             "label": "LOCO (ConvNeXt-B, 9 crops)"},
    "ldo": {"prefix": "E8_", "split": "leave_disease_out",
            "label": "LDO (DeepLabV3+/R50, 58 folds)"},
    "all": {"prefix": "E2_", "split": "standard",
            "label": "All at once (in-domain + LOCO + LDO)"},
}

# which models each mode renders; "all" renders every one
PANELS = {"in-domain": ["in-domain"], "loco": ["loco"], "ldo": ["ldo"],
          "all": ["in-domain", "loco", "ldo"]}

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="")

# A single shared password gates the whole app. Override both of these in the
# environment before exposing the app beyond localhost:
#
#     INSPECT_PASSWORD=...   the password a viewer must type
#     INSPECT_SECRET=...     any long random string, used to sign session cookies
#
# A random secret is generated when INSPECT_SECRET is unset, which is safe but
# logs everyone out whenever the server restarts.
PASSWORD = os.environ.get("INSPECT_PASSWORD", "plantseg")
app.secret_key = os.environ.get("INSPECT_SECRET") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

# Reachable without a session: the login page and its handler. Every asset is
# inlined in the HTML, so there is no static prefix to exempt.
OPEN_PATHS = {"/login", "/api/login"}

_lock = threading.RLock()      # reentrant: api_image holds it while get_model takes it
_frame = None
_class_map = None
_lut = None
_model_cache: dict[str, tuple] = {}


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #

def frame():
    global _frame
    if _frame is None:
        _frame = load_manifest(ROOT / "artifacts" / "manifest.csv")
    return _frame


def lut() -> np.ndarray:
    global _class_map, _lut
    if _lut is None:
        _class_map = load_class_map(ROOT / "artifacts" / "class_map.json")
        _lut = remap_lut(_class_map)
    return _lut


def num_classes() -> int:
    lut()                                     # ensures the class map is loaded
    return int(_class_map["num_classes"])


def _run_folds(mode: str) -> dict:
    """{plant: {disease_or_'': fold}} built from the run directories."""
    out: dict = {}
    for p in sorted(RUNS.glob(f"{MODES[mode]['prefix']}*")):
        tail = p.name.split("-", 1)[1]
        fold = tail[:-len("_A2_T1_s0")] if tail.endswith("_A2_T1_s0") else tail
        if mode == "loco":
            plant, disease = fold, ""
        else:
            plant, _, disease = fold.partition("_")
            disease = disease.replace("_", " ")
        out.setdefault(plant, {})[disease] = fold
    return out


def study_classes() -> list[dict]:
    global _class_map
    if _class_map is None:
        _class_map = load_class_map(ROOT / "artifacts" / "class_map.json")
    return _class_map["classes"]


def _plant_diseases() -> dict[str, list[str]]:
    """{plant: sorted diseases} for the study classes only."""
    out: dict[str, list[str]] = {}
    for c in study_classes():
        out.setdefault(c["plant"], set()).add(c["disease"])
    return {p: sorted(v) for p, v in out.items()}


def options_for(mode: str) -> list[dict]:
    """Alphabetical plant -> disease tree for a mode."""
    pd = _plant_diseases()
    if mode in ("in-domain", "all"):
        return [{"plant": p,
                 "diseases": [{"disease": d, "fold": None} for d in pd[p]]}
                for p in sorted(pd)]

    folds = _run_folds(mode)
    out = []
    for plant in sorted(folds):
        if mode == "loco":
            out.append({"plant": plant,
                        "diseases": [{"disease": d, "fold": folds[plant][""]}
                                     for d in pd.get(plant, [])]})
        else:
            out.append({"plant": plant,
                        "diseases": [{"disease": d, "fold": folds[plant][d]}
                                     for d in sorted(k for k in folds[plant] if k)]})
    return out


def fold_for(mode: str, plant: str, disease: str | None) -> str | None:
    """The fold whose test set the *browsing* mode lists."""
    if mode == "all":
        return None                     # browse the standard (in-domain) test set
    for entry in options_for(mode):
        if entry["plant"] != plant:
            continue
        for d in entry["diseases"]:
            if disease is None or d["disease"] == disease:
                return d["fold"]
    raise KeyError(f"no fold for {mode}/{plant}/{disease}")


def model_fold(model: str, plant: str, disease: str | None) -> str | None:
    """The fold for one model, or None when that model cannot serve the image.

    LOCO only exists for the 9 crops E6 covers, so most crops have no LOCO model.
    """
    if model in ("in-domain", "all"):
        return None
    folds = _run_folds(model)
    if plant not in folds:
        return None
    return folds[plant].get("" if model == "loco" else disease)


def run_id_for(mode: str, fold: str | None) -> str:
    if mode in ("in-domain", "all"):
        return "E2_dlv3r50_std_A2_T1_s0"
    kind = "loco" if mode == "loco" else "ldo"
    hits = sorted(p.name for p in RUNS.glob(f"{MODES[mode]['prefix']}*{kind}-{fold}_A2_T1_s0"))
    if not hits:
        raise KeyError(f"no run for {mode}/{fold}")
    return hits[0]


def run_for_model(model: str, plant: str, disease: str | None) -> Path | None:
    """Run directory for one model on one image, or None when unavailable."""
    fold = model_fold(model, plant, disease)
    if model != "in-domain" and fold is None:
        return None
    try:
        return RUNS / run_id_for(model, fold)
    except KeyError:
        return None


# Shown in place of a prediction panel when a model cannot serve the selection.
UNAVAILABLE_NOTES = {
    "loco": ("ConvNeXt-B LOCO was trained on 9 of the 14 crops. This crop has "
             "no LOCO model yet; it will be available once the DeepLabV3+ LOCO "
             "arm is retrained on all 14."),
    "ldo": "No leave-disease-out model exists for this selection.",
}


def panel_specs(mode: str, plant: str | None, disease: str | None) -> list[dict]:
    """Which models to render, and whether each can serve this selection."""
    out = []
    for model in PANELS.get(mode, [mode]):
        run_dir = run_for_model(model, plant, disease) if plant else None
        available = run_dir is not None and (run_dir / "ckpt_best.pt").exists()
        entry = {"id": model, "label": model, "available": available}
        if not available:
            entry["note"] = UNAVAILABLE_NOTES.get(
                model, "No model is available for this selection.")
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# model + inference
# --------------------------------------------------------------------------- #

def get_model(run_dir: Path):
    key = run_dir.name
    with _lock:
        if key in _model_cache:
            return _model_cache[key]
        cfg = load_config(run_dir / "config.resolved.yaml")
        dev = resolve_device("auto")
        model = build_model(cfg.model.arch, cfg.model.encoder,
                            int(_class_map["num_classes"]) if _class_map else 59, None).to(dev)
        load_checkpoint(run_dir / "ckpt_best.pt", model=model, map_location=dev)
        model.eval()
        mean, std = encoder_preprocessing(cfg.model.encoder, cfg.model.encoder_weights or "imagenet")
        _model_cache[key] = (model, cfg, dev, mean, std)
        return _model_cache[key]


def predict_maps(run_dir: Path, image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted class map, raw ground-truth label map) at input size.

    Held under ``_lock``: the Apple GPU backend is not safe to drive from several
    threads at once. Only this section is serialised -- the HTTP server itself
    runs threaded so that image and metadata requests do not queue behind it.
    """
    import torch

    lut()                                     # ensure the class map is loaded
    with _lock:
        model, cfg, dev, mean, std = get_model(run_dir)
        ds = SegDataset(frame(), DATA, paths=[image_path], seed=cfg.run.seed,
                        transform=SegTransform("A0", cfg.data.image_size, mean, std, train=False))
        item = ds[0]
        with torch.no_grad():
            pred_cls = model(item["image"].unsqueeze(0).to(dev)).argmax(1)[0].cpu().numpy()
        return pred_cls, item["mask"].numpy()


def iou_dice(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    inter = float((a & b).sum())
    union = float((a | b).sum())
    denom = float(a.sum() + b.sum())
    return (inter / union if union else float("nan"),
            2 * inter / denom if denom else float("nan"))


def image_confusion(run_dir: Path, name: str, img_path: str) -> np.ndarray:
    """Per-image class confusion matrix, cached on disk.

    Cached because the selection-level mIoU needs every image in the current
    filter, not just the page currently on screen.
    """
    cache_file = CACHE / "cm" / run_dir.name / f"{name}.npz"
    if cache_file.exists():
        return np.load(cache_file)["cm"]
    with _lock:
        if cache_file.exists():
            return np.load(cache_file)["cm"]
        pred_cls, gt_raw = predict_maps(run_dir, img_path)
        cm = ConfusionMatrix(num_classes())
        cm.update(pred_cls, apply_lut(gt_raw, lut()))
        agg = cm.aggregate()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, cm=agg)
        return agg


def pooled_miou(cm: np.ndarray) -> dict:
    """mIoU from a pooled confusion matrix, under both class-selection rules.

    ``miou``          mean per-class IoU over classes with ground-truth pixels.
    ``miou_plantseg`` mean per-class IoU over classes with union > 0, which is
                      what the PlantSeg benchmark's ``IoUMetric`` computes
                      (background included, zero-union classes skipped).

    The two agree exactly on the full in-domain test set, where every class has
    ground truth. They diverge on a subset: a class the model predicts but that
    has no ground truth in the subset is scored 0 by the PlantSeg rule and so
    drags its mean down.
    """
    tp = np.diag(cm).astype(np.float64)
    gt = cm.sum(axis=1).astype(np.float64)                 # ground-truth pixels per class
    union = (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm)).astype(np.float64)
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    sel_p, sel_u = gt > 0, union > 0
    return {
        "miou": float(iou[sel_p].mean()) if sel_p.any() else float("nan"),
        "n_classes": int(sel_p.sum()),
        "miou_plantseg": float(iou[sel_u].mean()) if sel_u.any() else float("nan"),
        "n_classes_plantseg": int(sel_u.sum()),
    }


def selection_miou(run_dir: Path, rows: list[dict]) -> dict:
    """Class-aware mIoU pooled over the current selection (in-domain only)."""
    if not rows:
        return {"available": False}
    total = np.zeros((num_classes(), num_classes()), dtype=np.int64)
    for r in rows:
        total += image_confusion(run_dir, r["name"], r["path"])
    out = pooled_miou(total)
    out.update({"available": True, "n_images": len(rows)})
    return out


def placeholder_png(text: str = "model not available") -> bytes:
    img = Image.new("RGB", (512, 512), (238, 241, 244))
    return png_bytes(np.asarray(img))


def _fit(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    if mask.shape[:2] == shape[:2]:
        return mask
    img = Image.fromarray((mask.astype(np.uint8) * 255))
    img = img.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(img) > 0


def overlay(image: np.ndarray, gt: np.ndarray | None, pred: np.ndarray | None) -> np.ndarray:
    gt = _fit(gt, image.shape)
    pred = _fit(pred, image.shape)
    out = image.astype(np.float32).copy()
    if gt is not None and pred is not None:
        both = gt & pred
        out[gt & ~pred] = (1 - ALPHA) * out[gt & ~pred] + ALPHA * np.array(GT_COLOUR)
        out[pred & ~gt] = (1 - ALPHA) * out[pred & ~gt] + ALPHA * np.array(PRED_COLOUR)
        out[both] = (1 - ALPHA) * out[both] + ALPHA * np.array(BOTH_COLOUR)
    elif gt is not None:
        out[gt] = (1 - ALPHA) * out[gt] + ALPHA * np.array(GT_COLOUR)
    elif pred is not None:
        out[pred] = (1 - ALPHA) * out[pred] + ALPHA * np.array(PRED_COLOUR)
    return np.clip(out, 0, 255).astype(np.uint8)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def split_paths(mode: str, fold: str | None, which: str) -> list[str]:
    sp = load_split(split_file(SPLITS, MODES[mode]["split"], fold))
    if which == "train+test":
        return list(sp["train"]) + list(sp["test"])
    return list(sp["test"])


def per_image_severity(run_dir: Path) -> dict:
    p = run_dir / "eval_test.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {x["name"]: {"gt_sev": x["gt_sev"], "pred_sev": x["pred_sev"],
                        "sev_err": abs(x["pred_sev"] - x["gt_sev"])}
            for x in d.get("per_image", [])}


def selection(mode: str, plant: str | None, disease: str | None, which: str) -> tuple[Path, list[dict]]:
    """Resolve the run and the filtered rows (all pages) for a selection."""
    fold = fold_for(mode, plant, disease) if plant else None
    run_dir = RUNS / run_id_for(mode, fold)
    f = frame().set_index("image_path")

    rows = []
    for p in split_paths(mode, fold, which) if fold is not None else split_paths(mode, None, which):
        if p not in f.index:
            continue
        r = f.loc[p]
        if hasattr(r, "iloc") and getattr(r, "ndim", 1) > 1:
            r = r.iloc[0]
        if plant and r["plant"] != plant:
            continue
        if disease and r["disease"] != disease:
            continue
        rows.append({"path": p, "name": str(r["name"]),
                     "plant": str(r["plant"]), "disease": str(r["disease"])})

    sev = per_image_severity(run_dir)
    for r in rows:
        r.update(sev.get(r["name"], {}))
    return run_dir, rows


def global_metrics(rows: list[dict]) -> dict:
    """MAE and R2 over the current selection."""
    gt = np.array([r["gt_sev"] for r in rows if "gt_sev" in r], float)
    pr = np.array([r["pred_sev"] for r in rows if "pred_sev" in r], float)
    if gt.size == 0:
        return {"n": 0}
    err = pr - gt
    sst = float(((gt - gt.mean()) ** 2).sum())
    return {"n": int(gt.size),
            "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / sst) if sst > 0 else float("nan"),
            "bias": float(err.mean())}


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #

@app.before_request
def _gate():
    path = request.path
    if path in OPEN_PATHS:
        return None
    if session.get("ok"):
        return None
    if path.startswith("/api/"):
        return jsonify({"error": "unauthorised"}), 401
    return redirect(url_for("login"))


@app.route("/login")
def login():
    if session.get("ok"):
        return redirect(url_for("index"))
    return send_file(HERE / "static" / "login.html")


@app.route("/api/login", methods=["POST"])
def api_login():
    body = request.get_json(silent=True) or request.form
    given = str(body.get("password", ""))
    if secrets.compare_digest(given, PASSWORD):
        session["ok"] = True
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "wrong password"}), 401


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/")
def index():
    if not session.get("ok"):
        return redirect(url_for("login"))
    return send_file(HERE / "static" / "index.html")


@app.route("/api/config")
def api_config():
    return jsonify({"modes": [{"id": k, "label": v["label"]} for k, v in MODES.items()]})


@app.route("/api/options")
def api_options():
    return jsonify({"plants": options_for(request.args.get("mode", "in-domain"))})


@app.route("/api/rows")
def api_rows():
    mode = request.args.get("mode", "in-domain")
    plant = request.args.get("plant") or None
    disease = request.args.get("disease") or None
    which = request.args.get("which", "test")
    page = max(1, int(request.args.get("page", 1)))
    per_page = max(1, min(50, int(request.args.get("per_page", 10))))

    if plant is None:
        return jsonify({"total": 0, "page": 1, "pages": 1, "rows": [], "summary": {"n": 0}})

    run_dir, rows = selection(mode, plant, disease, which)
    summary = global_metrics(rows)
    total = len(rows)
    start = (page - 1) * per_page
    return jsonify({"total": total, "page": page, "per_page": per_page,
                    "pages": max(1, (total + per_page - 1) // per_page),
                    "run_id": run_dir.name, "summary": summary,
                    "panels": panel_specs(mode, plant, disease),
                    "rows": rows[start:start + per_page]})


@app.route("/api/image")
def api_image():
    mode = request.args.get("mode", "in-domain")
    model = request.args.get("model") or PANELS.get(mode, [mode])[0]
    plant = request.args.get("plant") or None
    disease = request.args.get("disease") or None
    kind = request.args.get("kind", "original")
    name = request.args.get("name")

    hit = frame()
    hit = hit[hit["name"] == name]
    if hit.empty:
        return jsonify({"error": f"unknown image {name}"}), 404
    img_path = str(hit.iloc[0]["image_path"])

    if kind == "original":
        return send_file(DATA / img_path, mimetype="image/jpeg")

    run_dir = run_for_model(model, plant, disease)
    if run_dir is None or not (run_dir / "ckpt_best.pt").exists():
        return Response(placeholder_png(), mimetype="image/png")

    cache_file = CACHE / run_dir.name / f"{name}.{kind}.png"
    if cache_file.exists():
        return send_file(cache_file, mimetype="image/png")

    with _lock:
        if cache_file.exists():
            return send_file(cache_file, mimetype="image/png")
        image = np.asarray(Image.open(DATA / img_path).convert("RGB"))
        gt = pred = None
        if kind in ("gt", "pred", "compare"):
            pred_cls, gt_raw = predict_maps(run_dir, img_path)
            gt = (gt_raw != 0) if kind in ("gt", "compare") else None
            pred = (pred_cls != 0) if kind in ("pred", "compare") else None
        arr = overlay(image, gt, pred)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(png_bytes(arr))
    return send_file(cache_file, mimetype="image/png")


@app.route("/api/metrics")
def api_metrics():
    mode = request.args.get("mode", "in-domain")
    plant = request.args.get("plant") or None
    disease = request.args.get("disease") or None
    name = request.args.get("name")

    hit = frame()
    hit = hit[hit["name"] == name]
    if hit.empty:
        return jsonify({"error": "unknown image"}), 404
    img_path = str(hit.iloc[0]["image_path"])

    def one(model: str) -> dict:
        run_dir = run_for_model(model, plant, disease)
        out: dict = {"model": model}
        if run_dir is None:
            out["unavailable"] = True
            return out
        out.update(per_image_severity(run_dir).get(name, {}))
        try:
            pred_cls, gt_raw = predict_maps(run_dir, img_path)
            pred_fg, gt_fg = pred_cls != 0, gt_raw != 0
            out["fg_iou"], out["fg_dice"] = iou_dice(pred_fg, gt_fg)
            out["gt_px"] = int(gt_fg.sum())
            out["pred_px"] = int(pred_fg.sum())
        except Exception as exc:  # noqa: BLE001
            out["error"] = str(exc)
        return out

    return jsonify({"models": [one(m) for m in PANELS.get(mode, [mode])]})


@app.route("/api/miou")
def api_miou():
    """Class-aware mIoU pooled over the whole current selection.

    Only meaningful in-domain. Under crop or disease shift the held-out class
    has ground truth but can never be predicted, so it scores zero and drags the
    mean to the floor by construction -- the class-agnostic foreground metrics
    are the right measure there.
    """
    mode = request.args.get("mode", "in-domain")
    plant = request.args.get("plant") or None
    disease = request.args.get("disease") or None
    which = request.args.get("which", "test")

    if mode not in ("in-domain", "all"):
        return jsonify({"available": False,
                        "reason": "not defined under crop / disease shift"})
    if plant is None:
        return jsonify({"available": False})

    run_dir, rows = selection(mode, plant, disease, which)
    if len(rows) > 300:
        return jsonify({"available": False,
                        "reason": f"selection too large ({len(rows)} images)"})
    try:
        return jsonify(selection_miou(run_dir, rows))
    except Exception as exc:  # noqa: BLE001
        return jsonify({"available": False, "error": str(exc)})


if __name__ == "__main__":
    # threaded=True: a page fires dozens of image requests at once, and a single
    # worker makes new connections time out while it chews through them. The
    # Apple GPU is protected by _lock inside predict_maps instead.
    port = int(os.environ.get("PORT", "5000"))
    print("device:", resolve_device("auto"))
    print(f"listening on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
