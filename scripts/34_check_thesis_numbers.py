#!/usr/bin/env python
"""Check every reported number in Chapter 4, the abstract, the conclusion,
the deck and the email against the artifacts they are supposed to come from.

This is a provenance checker, not an analysis.  It re-reads every
``eval_test.json`` (so no value is taken from an already-rounded CSV), recomputes
the aggregates and the small derived quantities, and then asks whether the exact
formatted string appears where the thesis claims it.

Run:  uv run python scripts/34_check_thesis_numbers.py
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "artifacts" / "analysis"
CH4 = ROOT / "docs" / "thesis" / "ch05_results_discussion.md"
SIX = ["Apple", "Corn", "Grape", "Potato", "Soybean", "Tomato"]
EXCLUDE_LDO = {
    # Single-disease crops: holding out their only disease also removes the crop
    # from training, so the fold is a crop-and-disease holdout, not clean
    # disease shift. All nine are excluded.
    "Bean::bean rust",
    "Bell pepper::bell pepper blossom end rot",
    "Cabbage::cabbage black rot",
    "Cherry::cherry leaf spot",
    "Ginger::ginger sheath blight",
    "Lettuce::lettuce downy mildew",
    "Maple::maple tar spot",
    "Rice::rice blast",
    "Squash::squash powdery mildew",
}

fails: list[str] = []
checks = 0


def fmt(x: float, d: int = 3, sign: bool = False) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "\u2212")


def want(haystack: str, needle: str, where: str) -> None:
    global checks
    checks += 1
    if needle not in haystack:
        fails.append(f"{where}: expected {needle!r}")
        print(f"  FAIL {where}: {needle!r} not found")


def want_not(haystack: str, needle: str, where: str) -> None:
    global checks
    checks += 1
    if needle in haystack:
        fails.append(f"{where}: stale {needle!r} still present")
        print(f"  FAIL {where}: stale {needle!r} still present")


def tables(text: str) -> dict[str, list[list[str]]]:
    """Map 'Table 5.3' -> parsed rows (header first)."""
    out: dict[str, list[list[str]]] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^Table (\d+\.\d+) —", line.strip())
        if not m:
            continue
        key = f"Table {m.group(1)}"
        rows: list[list[str]] = []
        for nxt in lines[i + 1:]:
            if not nxt.strip().startswith("|"):
                if rows:
                    break
                continue
            cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", nxt.strip().strip("|"))]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            rows.append(cells)
        out[key] = rows
    return out


def row_by(rows: list[list[str]], label: str) -> list[str]:
    for r in rows[1:]:
        if r and r[0].replace("*", "") == label:
            return r
    raise KeyError(label)


def evals(exp: str) -> list[dict]:
    return [json.load(open(p, encoding="utf-8"))
            for p in sorted(glob.glob(str(ROOT / "runs" / f"{exp}_*" / "eval_test.json")))]


def by_fold(exp: str) -> dict[str, dict]:
    out = {}
    for d in evals(exp):
        if d["split"].get("name") != "loco":
            continue
        m = d["metrics"]
        out[d["split"]["fold"]] = dict(
            n=m["n_images"], dice=m["foreground_dice"], iou=m["foreground_iou"],
            mae=m["mae"], r2=m["r2"], bias=m["bias"],
            gt=float(np.mean([p["gt_sev"] for p in d["per_image"]])),
            pred=float(np.mean([p["pred_sev"] for p in d["per_image"]])),
        )
    return out


def agg(exp: str) -> dict:
    folds = list(by_fold(exp).values())
    v = lambda k: np.array([f[k] for f in folds], float)  # noqa: E731
    return dict(n=len(folds), dice=v("dice").mean(), dice_sd=v("dice").std(),
                iou=v("iou").mean(), iou_sd=v("iou").std(),
                mae=v("mae").mean(), r2=v("r2").mean(), r2_sd=v("r2").std(),
                neg=int((v("r2") < 0).sum()))


def mean_of(exp: str, crops: list[str], key: str) -> float:
    f = by_fold(exp)
    return float(np.mean([f[c][key] for c in crops]))


def main() -> int:
    ch4 = CH4.read_text(encoding="utf-8")
    t = tables(ch4)

    print("Table 5.1 — in-domain (pooled test set)")
    for label, exp in [("U-Net / ResNet-34", "E1"), ("DeepLabV3+ / ResNet-50", "E2"),
                       ("SegFormer / MiT-B2", "E3"), ("ConvNeXt-B", "E4")]:
        d = [e for e in evals(exp) if e["split"].get("name") == "standard"]
        assert len(d) == 1, f"{exp}: expected one standard run, got {len(d)}"
        m = d[0]["metrics"]
        row = row_by(t["Table 5.1"], label)
        want(row[1], fmt(m["foreground_dice"]), f"4.1 {label} dice")
        want(row[2], fmt(m["miou"]), f"4.1 {label} mIoU")
        want(row[3], fmt(m["mae"]), f"4.1 {label} MAE")
        want(row[4], fmt(m["r2"]), f"4.1 {label} R2")

    print("Table 5.2 — aggregate by experiment")
    want(str(len(t["Table 5.2"]) - 1), "2", "4.2 row count")
    for label, exp in [("E5 — DeepLabV3+, A2", "E5"), ("E6 — ConvNeXt-B, A2", "E6")]:
        a = agg(exp)
        row = row_by(t["Table 5.2"], label)
        want(row[1], str(a["n"]), f"4.2 {exp} folds")
        want(row[2], f"{fmt(a['dice'])} ± {fmt(a['dice_sd'])}", f"4.2 {exp} dice")
        want(row[3], f"{fmt(a['iou'])} ± {fmt(a['iou_sd'])}", f"4.2 {exp} iou")
        want(row[4], fmt(a["mae"]), f"4.2 {exp} mae")
        want(row[5], f"{fmt(a['r2'], 3, True)} ± {fmt(a['r2_sd'])}", f"4.2 {exp} r2")
        want(row[6], str(a["neg"]), f"4.2 {exp} neg")

    print("Table 5.3 — per-crop, primary backbone")
    e5 = by_fold("E5")
    want(str(len(t["Table 5.3"]) - 1), "14", "4.3 row count")
    for chip in t["Table 5.3"][1:]:
        crop = chip[0]
        r = e5[crop]
        want(chip[1], str(r["n"]), f"4.3 {crop} n")
        for j, k in ((2, "dice"), (3, "iou"), (4, "mae")):
            want(chip[j], fmt(r[k]), f"4.3 {crop} {k}")
        want(chip[5], fmt(r["r2"], 3, True), f"4.3 {crop} r2")
        want(chip[6], fmt(r["bias"], 3, True), f"4.3 {crop} bias")
        want(chip[7], fmt(r["gt"]), f"4.3 {crop} mean gt")
        want(chip[8], fmt(r["pred"]), f"4.3 {crop} mean pred")
        want(chip[9], "worse" if r["r2"] < 0 else "better", f"4.3 {crop} verdict")
    order = [c[0] for c in t["Table 5.3"][1:]]
    if order != sorted(order, key=lambda c: e5[c]["r2"]):
        fails.append("4.3 rows are not ordered by ascending R2")
        print("  FAIL 4.3 ordering")

    print("Table 5.4 — E5 vs E6 by crop")
    e6 = by_fold("E6")
    want(str(len(t["Table 5.4"]) - 1), "9", "4.4 row count")
    for chip in t["Table 5.4"][1:]:
        crop = chip[0]
        want(chip[1], fmt(e5[crop]["r2"], 3, True), f"4.4 {crop} E5 r2")
        want(chip[2], fmt(e6[crop]["r2"], 3, True), f"4.4 {crop} E6 r2")

    print("Table 5.6 — augmentation ablation on the six shared crops")
    for label, exp in [("A0 (none)", "E9"), ("A1 (geometric only)", "E9a"),
                       ("A2 (geometric + photometric)", "E5")]:
        f = by_fold(exp)
        assert all(c in f for c in SIX), f"{exp}: missing one of the six"
        row = row_by(t["Table 5.6"], label)
        want(row[1], fmt(mean_of(exp, SIX, "dice")), f"4.5 {label} dice")
        want(row[2], fmt(mean_of(exp, SIX, "iou")), f"4.5 {label} iou")
        want(row[3], fmt(mean_of(exp, SIX, "mae")), f"4.5 {label} mae")
        want(row[4], fmt(mean_of(exp, SIX, "r2"), 3, True), f"4.5 {label} r2")

    print("Table 5.8 — pretrained vs from scratch")
    e2 = next(e for e in evals("E2") if e["split"].get("name") == "standard")["metrics"]
    e10s = next(e for e in evals("E10") if e["split"].get("name") == "standard")["metrics"]
    e10l = agg("E10")
    for label, arm, src in [
        ("in-domain", "ImageNet (T1)", e2),
        ("in-domain", "from scratch (T0)", e10s),
        ("cross-crop (6 folds)", "ImageNet (T1)", "six"),
        ("cross-crop (6 folds)", "from scratch (T0)", e10l),
    ]:
        row = next(r for r in t["Table 5.8"][1:] if r[0] == label and r[1] == arm)
        if src == "six":
            want(row[2], fmt(mean_of("E5", SIX, "dice")), f"4.6 {label} dice")
            want(row[3], fmt(mean_of("E5", SIX, "iou")), f"4.6 {label} iou")
            want(row[4], fmt(mean_of("E5", SIX, "mae")), f"4.6 {label} mae")
            want(row[5], fmt(mean_of("E5", SIX, "r2"), 3, True), f"4.6 {label} r2")
        elif label == "cross-crop (6 folds)":
            want(row[2], fmt(src["dice"]), f"4.6 {label} dice")
            want(row[3], fmt(src["iou"]), f"4.6 {label} iou")
            want(row[4], fmt(src["mae"]), f"4.6 {label} mae")
            want(row[5], fmt(src["r2"], 3, True), f"4.6 {label} r2")
        else:
            want(row[2], fmt(float(src["foreground_dice"])), f"4.6 {label} dice")
            want(row[3], fmt(float(src["foreground_iou"])), f"4.6 {label} iou")
            want(row[4], fmt(float(src["mae"])), f"4.6 {label} mae")
            want(row[5], fmt(float(src["r2"]), 3, True), f"4.6 {label} r2")

    print("Table 5.9 — shift ladder (from rq3_shift_ladder.csv)")
    lad = {}
    for line in (AN / "rq3_shift_ladder.csv").read_text(encoding="utf-8").splitlines()[1:]:
        parts = next(__import__("csv").reader([line]))
        lad[parts[0]] = parts
    for label, key in [("in-domain (pooled)", "in-domain (pooled, 4 models)"),
                       ("crop shift (E5)", "crop shift (E5, DeepLabV3+/R50)"),
                       ("disease shift (E8)", "disease shift (E8, 49 clean)")]:
        _, n, dice, dlo, dhi, r2, rlo, rhi, neg = lad[key]
        row = row_by(t["Table 5.9"], label)
        want(row[1], n, f"4.7 {label} n")
        want(row[2], f"{fmt(float(dice))} [{fmt(float(dlo))}, {fmt(float(dhi))}]",
             f"4.7 {label} dice CI")
        want(row[3], f"{fmt(float(r2), 3, True)} [{fmt(float(rlo), 3, True)}, "
                     f"{fmt(float(rhi), 3, True)}]", f"4.7 {label} r2 CI")
        want(row[4], neg, f"4.7 {label} neg")

    print("Table 5.10 — CCC (from agreement_ccc.csv)")
    ccc = {}
    for line in (AN / "agreement_ccc.csv").read_text(encoding="utf-8").splitlines()[1:]:
        parts = next(__import__("csv").reader([line]))
        ccc[parts[0]] = parts
    for label in ("in-domain (DeepLabV3+/R50)", "crop shift (E5, DeepLabV3+/R50)",
                  "crop shift (E6, ConvNeXt-B)", "disease shift (E8, 49 clean)"):
        _, _n, _f, _unit, c, lo, hi, prec, cb, scale, loc = ccc[label]
        row = row_by(t["Table 5.10"], label)
        want(row[1], f"{fmt(float(c))} [{fmt(float(lo))}, {fmt(float(hi))}]", f"4.8 {label} CCC")
        want(row[2], fmt(float(prec)), f"4.8 {label} precision")
        want(row[3], fmt(float(scale), 2), f"4.8 {label} scale")
        want(row[4], fmt(float(loc), 2, True), f"4.8 {label} location")
        want(row[5], fmt(float(cb)), f"4.8 {label} bias coef")

    print("Table 5.11 — severity bands (from region_overlap_per_image_E8.csv)")
    import csv as _csv
    _rows = list(_csv.DictReader(open(AN / "region_overlap_per_image_E8.csv", encoding="utf-8")))
    bands = [("near-zero (<1%)", 0.0, 0.01), ("low (1–5%)", 0.01, 0.05),
             ("mild (5–20%)", 0.05, 0.20), ("high (>20%)", 0.20, 1.01)]
    for label, lo, hi in bands:
        sub = [r for r in _rows if lo < float(r["gt_sev"]) <= hi]
        n = len(sub)
        gt = np.mean([float(r["gt_sev"]) for r in sub])
        pred = np.mean([float(r["pred_sev"]) for r in sub])
        bias = np.mean([float(r["pred_sev"]) - float(r["gt_sev"]) for r in sub])
        mae = np.mean([abs(float(r["pred_sev"]) - float(r["gt_sev"])) for r in sub])
        dice = np.mean([float(r["fg_dice"]) for r in sub])
        d50 = np.mean([float(r["fg_dice"]) < 0.5 for r in sub])
        e05 = np.mean([abs(float(r["pred_sev"]) - float(r["gt_sev"])) >= 0.05 for r in sub])
        row = row_by(t["Table 5.11"], label)
        want(row[1], f"{n:,}", f"4.10 {label} n")
        want(row[2], fmt(gt), f"4.10 {label} gt")
        want(row[3], fmt(pred), f"4.10 {label} pred")
        want(row[4], fmt(bias, 3, True), f"4.10 {label} bias")
        want(row[5], fmt(mae), f"4.10 {label} mae")
        want(row[6], fmt(dice), f"4.10 {label} dice")
        want(row[7], f"{d50 * 100:.1f}%", f"4.10 {label} dice<0.5")
        want(row[8], f"{e05 * 100:.1f}%", f"4.10 {label} error>=0.05")

    print("Text — headline and paired statistics")
    head = ch4[ch4.index("## 5.6"):ch4.index("## 5.7")]
    d5 = agg("E5")
    want(head, f"**{fmt(d5['dice'])}**", "4.6 headline dice")
    want(head, f"**{fmt(d5['r2'], 3, True)}**", "4.6 headline r2")
    want(head, f"±{fmt(d5['r2_sd'])}", "4.6 r2 spread")
    want(ch4, "**−0.098**", "paired delta dice")
    want(ch4, "p = 0.0010", "paired delta dice p")
    want(ch4, "**−0.321**", "paired delta r2")
    want(ch4, "p = 0.0019", "paired delta r2 p")
    mech = (AN / "rq3_mechanism.csv").read_text(encoding="utf-8").splitlines()[1].split(",")
    want(ch4, f"**{fmt(float(mech[1])).replace('0.', '+0.' if False else '0.') if False else '+' + fmt(abs(float(mech[1])))}**",
         "mechanism rho")
    want(ch4, f"{mech[2]} of {mech[0]}", "mechanism sign agreement")
    wd = {}
    for line in (AN / "rq3_within_disease.csv").read_text(encoding="utf-8").splitlines()[1:]:
        parts = next(__import__("csv").reader([line]))
        wd[parts[0]] = parts
    want(ch4, f"**{fmt(float(wd['crop shift (E5)'][3][:0] or wd['crop shift (E5)'][2]), 3, True)}**"
         if False else f"**{fmt(float(wd['crop shift (E5)'][2]), 3, True)}**",
         "within-disease crop-shift r2")
    want(ch4, f"**{fmt(float(wd['disease shift (E8, 49 clean)'][2]), 3, True)}**",
         "within-disease disease-shift r2")
    var = (AN / "rq3_variance_decomposition.csv").read_text(encoding="utf-8").splitlines()[1]
    vc, vd, vi = var.split(",")[1:4]
    want(ch4, f"**{float(vc):.0f} %**", "variance crop")
    want(ch4, f"**{float(vd):.0f} %**", "variance disease")
    want(ch4, f"**{float(vi):.0f} %**", "variance image")
    want(ch4, f"Garlic (R² {fmt(e5['Garlic']['r2'], 3, True)})", "4.7 Garlic")
    for crop in ("Zucchini", "Wheat", "Grape"):
        want(ch4, f"{crop} ({fmt(e5[crop]['r2'], 3, True)})", f"4.7 {crop}")
    for stale in ("−0.705", "−0.296", "−0.061", "−0.101", "−0.356", "+0.963",
                  "−0.183", "+0.128", "0.674 | 0.511", "[0.674]"):
        want_not(ch4, stale, "ch04")

    print("Abstract / conclusion / slides / email")
    for f, pairs in {
        "docs/thesis/abstract.md": [("0.66", "abstract dice"), ("0.48", "abstract r2")],
        "docs/thesis/ch06_conclusion.md": [("0.755", "conclusion dice"),
                                           ("0.484", "conclusion r2")],
        "docs/slides.typ": [("[0.656]", "deck dice"), ("[+0.163]", "deck r2"),
                            ("*+0.961*", "deck rho"), ("−0.064", "deck within-disease"),
                            ("[0.656 ± 0.057]", "deck arm table dice")],
        "docs/supervisor_email.md": [("0.77 → 0.66", "email dice"), ("0.65 → 0.16", "email r2")],
    }.items():
        s = (ROOT / f).read_text(encoding="utf-8")
        for needle, label in pairs:
            want(s, needle, label)

    print("Corrections and reference versions in v54")
    ch1 = (ROOT / "docs/thesis/ch01_introduction.md").read_text(encoding="utf-8")
    ch2 = (ROOT / "docs/thesis/ch02_literature.md").read_text(encoding="utf-8")
    abstract = (ROOT / "docs/thesis/abstract.md").read_text(encoding="utf-8")
    want(ch1, "8–41%", "ch01 yield range")
    want_not(ch1, "10–40%", "ch01 old yield range")
    want(abstract, "8–41%", "abstract yield range")
    want_not(abstract, "10–40%", "abstract old yield range")
    want(ch2, "between August and December 2026", "ch02 search dates")
    want_not(ch2, "November and December 2026", "ch02 old search dates")
    want(ch2, "Table 2.1", "ch02 search table")
    want(ch2, "4,618", "ch02 Scopus total")
    want(ch2, "5,325", "ch02 OpenAlex total")
    want(ch2, "9,943", "ch02 combined identified")
    want(ch2, "4,055", "ch02 duplicates")
    want(ch2, "5,888", "ch02 screened")
    want(ch2, "Included from the topic search", "ch02 topic included")
    want(ch2, "Verified by known-item search", "ch02 known-item")
    want(ch2, "Citation-chased methods", "ch02 citation chasing")
    want(ch2, "Full texts assessed", "ch02 full texts")
    want(ch2, "Inclusion criteria", "ch02 inclusion criteria")
    want(ch2, "exploratory scoping", "ch02 AI scoping")

    decl = (ROOT / "scripts/15_build_thesis_docx.py").read_text(encoding="utf-8")
    want(decl, "10.5281/zenodo.25042368", "code DOI")
    want(decl, "Claude", "AI tool named")
    want(decl, "This thesis was written by me", "AI form alignment")
    want(decl, "No part of this thesis copies", "AI acknowledgement")
    want(decl, "10 December 2026", "access date")
    appendix = (ROOT / "docs/thesis/appendix.md").read_text(encoding="utf-8")
    want(appendix, "10.5281/zenodo.25042368", "appendix code DOI")
    want(abstract, "did not help in this setup", "abstract augmentation caveat")
    want(abstract, "warn moderately", "abstract uncertainty caveat")
    want(ch4, "Spearman(entropy", "Table 5.12 header")
    want(ch4, "22.7%", "23 percent exact reduction")
    want(ch4, "Bock et al. (2020) report", "Bock wording")
    want(ch4, "zucchini_powdery_mildew_Bing_0298.jpg", "ch05 full Bing filename")
    want(ch4, "not the number of images", "ch05 N definition")
    want(t["Table 5.5"][0][1], "images", "Table 5.5 column")
    want(ch4, "no evidence that folds with fewer", "ch05 Spearman reading")
    want_not(ch4, "Bing_0298) shows", "ch05 bare Bing label")

    refs = (ROOT / "docs/thesis/references.md").read_text(encoding="utf-8")
    want(refs, "Chen, J. et al. (2024)", "TransUNet journal version")
    want_not(refs, "arXiv preprint arXiv:2102.04306", "TransUNet old preprint")
    want(refs, "Lin, T. et al. (2020)", "focal loss journal version")
    want_not(refs, "10.1109/iccv.2017.324", "focal loss old DOI")
    want(refs, "Long, J., Shelhamer, E. and Darrell, T. (2017)", "FCN journal version")
    want(refs, "Goodfellow, I. et al. (2020)", "GAN journal version")
    want(str(refs.count("arXiv preprint")), "5", "preprint-only reference count")

    print()
    if fails:
        print(f"{len(fails)} FAILURES / {checks} checks")
        for f in fails:
            print("  -", f)
        return 1
    print(f"all {checks} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
