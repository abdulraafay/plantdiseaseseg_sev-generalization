#!/usr/bin/env python
"""Build the final video-defence deck (13 slides, LJMU structure).

Structure follows docs/guidelines/69392236-...-Video-Presentation.pdf:
title, 2 introduction, 1 aim, 2 literature, 1 method, 3-4 results, 2 conclusion.
Speaker notes carry the spoken script.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "presentation" / "assets"
OUT = ROOT / "docs" / "presentation" / "LJMU_MSc_Video_Defense_Syed_Abdul_Raafay.pptx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2F, 0x5C, 0x99)
TEAL = RGBColor(0x1F, 0x7A, 0x8C)
GREEN = RGBColor(0x1B, 0x7F, 0x3B)
RED = RGBColor(0xB3, 0x26, 0x1E)
AMBER = RGBColor(0xB2, 0x6A, 0x00)
GRAY = RGBColor(0x4D, 0x4D, 0x4D)
MID = RGBColor(0xD9, 0xE2, 0xF3)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
PALE = RGBColor(0xE8, 0xF1, 0xE8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, body, size=18, bold=False, color=NAVY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False,
         spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    r = p.add_run()
    r.text = body
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return box


def bullets(slide, x, y, w, h, items, size=17, color=GRAY, gap=8, lead="•  "):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = lead + item
        p.line_spacing = 1.0
        p.space_after = Pt(gap)
        for r in p.runs:
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return box


def card(slide, x, y, w, h, fill=LIGHT, line=MID, radius=0.06):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(1)
    shp.shadow.inherit = False
    try:
        shp.adjustments[0] = radius
    except Exception:
        pass
    return shp


def image(slide, path, x, y, w=None, h=None):
    iw, ih = Image.open(path).size
    if w is not None and h is None:
        h = w * ih / iw
    elif h is not None and w is None:
        w = h * iw / ih
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def frame(slide, kicker, title):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.10))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    text(slide, 0.70, 0.30, 11.9, 0.30, kicker.upper(), 11, True, BLUE)
    text(slide, 0.70, 0.62, 11.9, 0.95, title, 27, True, NAVY, spacing=0.95)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.70), Inches(1.58),
                                  Inches(11.93), Inches(0.012))
    line.fill.solid(); line.fill.fore_color.rgb = MID; line.line.fill.background()


def footer(slide, n):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.70), Inches(7.06),
                                  Inches(11.93), Inches(0.010))
    line.fill.solid(); line.fill.fore_color.rgb = MID; line.line.fill.background()
    text(slide, 0.70, 7.12, 9.8, 0.22,
         "Cross-Crop Generalisation of Deep Segmentation  ·  Syed Abdul Raafay",
         8, False, GRAY)
    text(slide, 11.8, 7.12, 0.85, 0.22, str(n), 9, True, BLUE, PP_ALIGN.RIGHT)


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.05),
                            Inches(0.10), Inches(5.20))
accent.fill.solid(); accent.fill.fore_color.rgb = TEAL; accent.line.fill.background()
text(s, 1.18, 1.10, 11.2, 1.9,
     "Cross-Crop Generalisation of Deep Segmentation for Plant-Disease Localisation and Severity Estimation",
     34, True, WHITE, spacing=1.02)
text(s, 1.18, 3.25, 10.8, 0.45, "Final video presentation  ·  Master of Science in Machine Learning and AI",
     17, False, RGBColor(0xBD, 0xD7, 0xEE))
text(s, 1.18, 4.15, 8.8, 0.45, "Syed Abdul Raafay  ·  Student ID 1229743", 18, True, WHITE)
text(s, 1.18, 4.65, 8.0, 0.38, "Supervisor: Dr Gunjan Chhabra", 14, False, RGBColor(0xBD, 0xD7, 0xEE))
text(s, 1.18, 5.05, 9.0, 0.38,
     "School of Computer Science and Mathematics  ·  Liverpool John Moores University  ·  December 2026",
     11, False, RGBColor(0xA9, 0xC4, 0xDF))
notes(s, "Hello. My name is Syed Abdul Raafay, student ID 1229743. My thesis asks a practical question: when a segmentation model is deployed on a crop it has never seen, does the severity number it produces still mean anything? The short answer is that the mask travels much better than the number. I will show how I tested that, why it happens, and what it means for deployment.")


# ---------------------------------------------------------------- 2 problem
s = prs.slides.add_slide(BLANK)
frame(s, "The problem", "A label tells you what. A grower needs how much.")
bullets(s, 0.72, 1.90, 5.05, 2.9, [
    "Plant pests and diseases remove 8–41% of potential yield.",
    "Classification stops at a label: diseased or not.",
    "Treatment depends on the amount: spray, dose, harvest, destroy.",
], 14.5, GRAY, 10)
image(s, ASSETS / "qual_good_panels.png", 6.05, 1.88, 6.75)
text(s, 6.05, 4.02, 6.75, 0.40,
     "Input, ground truth and prediction. The mask gives a number: the diseased share of the image.",
     9.5, False, GRAY, italic=True)
chips = [("Label", GRAY), ("Mask", BLUE), ("Number", GREEN)]
for i, (lab, col) in enumerate(chips):
    cx = 0.72 + i * 1.62
    card(s, cx, 3.78, 1.35, 0.58, WHITE, col)
    text(s, cx + 0.06, 3.90, 1.23, 0.30, lab, 11, True, col, PP_ALIGN.CENTER)
    if i < 2:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(cx + 1.38), Inches(3.97),
                                Inches(0.20), Inches(0.20))
        ar.fill.solid(); ar.fill.fore_color.rgb = MID; ar.line.fill.background()
card(s, 6.05, 4.50, 6.75, 0.90, LIGHT, MID)
text(s, 6.22, 4.62, 6.40, 0.66,
     "The mask is the bridge: it localises the disease and gives the severity number.",
     11, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
box = card(s, 0.72, 5.62, 11.93, 0.95, PALE, GREEN)
text(s, 1.00, 5.72, 11.4, 0.75,
     "Severity is the quantity that changes a decision. The thesis asks whether that number survives a new crop.",
     19, True, GREEN, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.62, 11.9, 0.25,
     "Sources: Savary et al. (2019); Hughes and Salathé (2015); Mohanty et al. (2016); Singh et al. (2020); Wei et al. (2026).",
     8, False, GRAY)
footer(s, 2)
notes(s, "Plant pests and diseases remove an estimated 8–41% of potential yield across major crops. A grower already knows the difference between a sick leaf and a healthy one; the hard decision is how much. Classification gives a label. Segmentation gives a mask, and the mask gives a fraction: the share of the image that is diseased. That fraction is the severity proxy. It is the number that changes the decision—spray or not, dose, harvest, destroy. The whole thesis rests on the difference between finding the disease and measuring it.")


# ---------------------------------------------------------------- 3 gap
s = prs.slides.add_slide(BLANK)
frame(s, "The gap", "Models are tested where they were trained. Severity is rarely tested where it matters.")
items = [
    ("1", "Seen crop", "High Dice, high R². A random split can place near-duplicates on both sides, so the number is optimistic.", BLUE),
    ("2", "New crop", "The model loses the leaf shape, colour and background. Localisation may survive; severity is the open question.", TEAL),
    ("3", "New disease", "The crop stays, the disease leaves. A second shift, usually confounded with the first.", AMBER),
]
for i, (num, head, body, col) in enumerate(items):
    x = 0.72 + i * 4.02
    card(s, x, 1.95, 3.78, 2.75, LIGHT, MID)
    circle = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.22), Inches(2.12), Inches(0.42), Inches(0.42))
    circle.fill.solid(); circle.fill.fore_color.rgb = col; circle.line.fill.background()
    text(s, x + 0.22, 2.15, 0.42, 0.32, num, 14, True, WHITE, PP_ALIGN.CENTER)
    text(s, x + 0.78, 2.12, 2.7, 0.35, head, 17, True, NAVY)
    text(s, x + 0.22, 2.72, 3.32, 1.45, body, 13, False, GRAY, spacing=1.02)
    tag = ["Random split", "Leave-one-crop-out", "Leave-one-disease-out"][i]
    text(s, x + 0.22, 4.22, 3.32, 0.25, tag, 9.5, True, col)
box = card(s, 0.72, 5.05, 11.93, 1.30, RGBColor(0xFD, 0xF0, 0xE8), AMBER)
text(s, 1.00, 5.20, 11.35, 0.98,
     "No controlled study holds the training recipe fixed and asks which output survives an unseen crop: the mask or the severity number.",
     18, True, AMBER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.55, 11.9, 0.25,
     "Sources: Hughes and Salathé (2015); Mohanty et al. (2016); Singh et al. (2020); Northcutt et al. (2021); Barz and Denzler (2020).",
     8, False, GRAY)
footer(s, 3)
notes(s, "Most plant-disease models are trained and tested on the same crops, often with a random split. That answers whether the model can interpolate. It does not answer whether it transfers. Public datasets are also scraped, so near-duplicates can inflate a random split. The literature rarely separates two shifts: a new crop and a new disease. And it rarely asks whether severity, as distinct from localisation, survives either. That is the gap.")


# ---------------------------------------------------------------- 4 aim
s = prs.slides.add_slide(BLANK)
frame(s, "Aim and objectives", "One aim, four questions.")
text(s, 0.72, 1.86, 11.9, 0.72,
     "Test whether a model that localises disease well on seen crops can be trusted to report severity on a crop it has never seen.",
     20, True, NAVY)
rqs = [
    ("RQ1", "Does localisation transfer?", "Foreground Dice under leave-one-crop-out.", BLUE),
    ("RQ2", "Does severity transfer?", "MAE, R² and CCC against a crop-mean baseline.", TEAL),
    ("RQ3", "Do augmentation and pretraining help?", "A0/A1/A2 and T1 versus T0 under the same folds.", AMBER),
    ("RQ4", "Can uncertainty flag failures?", "AUROC, risk–coverage and referral budgets.", GREEN),
]
for i, (tag, q, note, col) in enumerate(rqs):
    x = 0.72 + (i % 2) * 6.05
    y = 2.78 + (i // 2) * 1.95
    card(s, x, y, 5.85, 1.72, LIGHT, MID)
    text(s, x + 0.22, y + 0.16, 0.80, 0.30, tag, 13, True, col)
    text(s, x + 1.02, y + 0.12, 4.60, 0.40, q, 17, True, NAVY)
    text(s, x + 1.02, y + 0.58, 4.55, 0.45, note, 12, False, GRAY, spacing=1.0)
    second = [
        "Does the mask still find diseased tissue?",
        "Does the number still track the truth?",
        "Do the standard mitigations change either answer?",
        "Can the model flag its own failures?",
    ][i]
    text(s, x + 1.02, y + 1.12, 4.55, 0.40, second, 10.5, False, GRAY, italic=True)
text(s, 0.72, 6.70, 11.9, 0.28,
     "The answer must separate the mask from the number.",
     13, True, BLUE)
footer(s, 4)
notes(s, "The aim is to test whether a model that localises disease well on seen crops can be trusted to report severity on an unseen crop. Four questions follow. RQ1: does localisation transfer? RQ2: does severity transfer? RQ3: do augmentation and pretraining change the answer? RQ4: can uncertainty flag the failures? The order matters: if the mask fails, the number is hard to interpret; if the number fails while the mask holds, that is a different problem.")


# ---------------------------------------------------------------- 5 lit 1
s = prs.slides.add_slide(BLANK)
frame(s, "Literature review (1/2)", "Segmentation is mature. Severity is the weak link.")
blocks = [
    ("Classification → field", "PlantVillage and PlantDoc: high accuracy in the lab, a visible drop in the field. The data, not the architecture, drives much of the gap.", BLUE),
    ("Segmentation", "U-Net, DeepLabV3+, SegFormer and ConvNeXt produce strong masks. The families differ in inductive bias, cost and data appetite.", TEAL),
    ("Severity", "Leaf-relative vs image-relative. Human raters disagree; ordinal scales distort distance. A severity score needs agreement analysis, not just correlation.", AMBER),
]
for i, (head, body, col) in enumerate(blocks):
    x = 0.72 + i * 4.02
    card(s, x, 1.95, 3.78, 2.05, LIGHT, MID)
    text(s, x + 0.22, 2.10, 3.30, 0.34, head, 15, True, col)
    text(s, x + 0.22, 2.55, 3.32, 1.35, body, 12.5, False, GRAY, spacing=1.02)
text(s, 0.72, 4.22, 5.7, 0.35, "The four architectures compared", 13, True, NAVY)
archs = [("U-Net", "ResNet-34"), ("DeepLabV3+", "ResNet-50"), ("SegFormer", "MiT-B2"), ("ConvNeXt-B", "ConvNeXt-Base")]
for i, (a, b) in enumerate(archs):
    x = 0.72 + i * 2.95
    card(s, x, 4.60, 2.72, 1.05, WHITE, MID)
    text(s, x + 0.14, 4.70, 2.45, 0.32, a, 13, True, NAVY)
    text(s, x + 0.14, 5.02, 2.45, 0.28, b, 10, False, GRAY)
    role = ["cheap baseline", "reference model", "transformer arm", "modern backbone"][i]
    text(s, x + 0.14, 5.28, 2.45, 0.24, role, 9, True, BLUE)
text(s, 0.72, 5.86, 11.9, 0.28,
     "Chosen to span the main design families under a fixed budget, not for convenience.",
     10, False, GRAY, italic=True)
text(s, 0.72, 6.45, 11.9, 0.28,
     "Sources: Long et al. (2017); Ronneberger et al. (2015); Chen et al. (2018); Xie et al. (2021); Liu et al. (2022); Bock et al. (2020); Chiang and Bock (2021).",
     8, False, GRAY)
footer(s, 5)
notes(s, "Segmentation is a mature field. U-Net, DeepLabV3+, SegFormer and ConvNeXt all produce strong masks on the crops they are trained on. Severity is less mature. There are two definitions—leaf-relative and image-relative—and they agree only when the leaf fills the frame. Human assessors disagree with each other, and ordinal scales distort the distance between categories. So a severity number needs an agreement analysis, not just a correlation. That is why I report Dice, R² and Lin's CCC together.")


# ---------------------------------------------------------------- 6 lit 2
s = prs.slides.add_slide(BLANK)
frame(s, "Literature review (2/2)", "Shift is studied. The right comparison is not.")
cols = [
    ("Domain shift", [
        "Covariate shift changes appearance; concept shift changes the label mapping.",
        "LOCO contains both: a new crop and its diseases leave together.",
        "Adaptation needs target images; generalisation does not. DomainBed: tuned ERM is hard to beat.",
    ], BLUE),
    ("Uncertainty and referral", [
        "MC dropout and deep ensembles are principled but multiply inference cost.",
        "Entropy and maximum softmax probability are cheap single-pass scores.",
        "Calibration degrades under shift; selective prediction trades coverage for error.",
    ], TEAL),
]
for i, (head, items, col) in enumerate(cols):
    x = 0.72 + i * 6.05
    card(s, x, 1.95, 5.82, 2.65, LIGHT, MID)
    text(s, x + 0.24, 2.10, 5.3, 0.35, head, 17, True, col)
    bullets(s, x + 0.24, 2.58, 5.30, 1.85, items, 12.5, GRAY, 8)
box = card(s, 0.72, 4.95, 11.93, 1.05, PALE, GREEN)
text(s, 1.00, 5.07, 11.35, 0.80,
     "Gap: a controlled cross-crop comparison of localisation and severity, with a mechanism and a referral test.",
     17, True, GREEN, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.55, 11.9, 0.28,
     "Sources: Ben-David et al. (2009); Gulrajani and Lopez-Paz (2021); Ovadia et al. (2019); Geifman and El-Yaniv (2017); Gal and Ghahramani (2016); Lakshminarayanan et al. (2017).",
     8, False, GRAY)
footer(s, 6)
notes(s, "Domain shift is well studied, but most adaptation methods need unlabelled target data. Here the new crop is completely unseen. DomainBed shows that a well-tuned ERM baseline is hard to beat, so I do not assume a specialised method will help. Uncertainty is the other literature: MC dropout, ensembles, entropy, MSP. Calibration degrades under shift, and selective prediction gives a risk–coverage framework. The gap is a controlled comparison of localisation and severity under the same shift, with a mechanism and a referral test.")


# ---------------------------------------------------------------- 7 method
s = prs.slides.add_slide(BLANK)
frame(s, "Method", "One corpus, one recipe, two holdouts.")
steps = [
    ("PlantSeg", "7,774 field images\n115 categories"),
    ("Clean", "−328 duplicates\n−diseases <50 images"),
    ("Corpus", "5,868 images\n23 crops · 58 classes"),
    ("Models", "U-Net · DeepLabV3+\nSegFormer · ConvNeXt-B"),
    ("Holdouts", "LOCO 14 crops\nLDO 58 diseases"),
]
for i, (head, body) in enumerate(steps):
    x = 0.72 + i * 2.44
    card(s, x, 1.92, 2.20, 1.45, LIGHT, MID)
    text(s, x + 0.14, 2.02, 1.95, 0.30, head, 13, True, BLUE)
    text(s, x + 0.14, 2.38, 1.95, 0.85, body, 10.5, False, GRAY, spacing=0.98)
    if i < 4:
        arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.23), Inches(2.52),
                                   Inches(0.18), Inches(0.24))
        arrow.fill.solid(); arrow.fill.fore_color.rgb = MID; arrow.line.fill.background()
cards = [
    ("Fixed recipe", "512×512 · 20k iterations · ce_dice · AdamW + polynomial · one seed", BLUE),
    ("Metrics", "Foreground Dice / IoU · MAE · R² · Lin's CCC · crop-mean baseline", TEAL),
    ("Statistics", "Fold bootstrap · paired Wilcoxon · FDR · 72 folds for the mechanism", AMBER),
]
for i, (head, body, col) in enumerate(cards):
    x = 0.72 + i * 4.02
    card(s, x, 3.85, 3.78, 1.30, WHITE, MID)
    text(s, x + 0.20, 3.98, 3.4, 0.30, head, 14, True, col)
    text(s, x + 0.20, 4.32, 3.38, 0.70, body, 11, False, GRAY, spacing=1.0)
text(s, 0.72, 5.22, 11.9, 0.55,
     "E5 is the primary arm (DeepLabV3+, 14 crops). E6 is the ConvNeXt-B robustness check (9 crops). E8 is the full disease sweep (58 folds, 49 clean).",
     12, False, GRAY)
card(s, 0.72, 5.90, 11.93, 0.55, LIGHT, MID)
text(s, 0.95, 5.98, 11.45, 0.38,
     "Why these choices: one recipe isolates the architecture; LOCO isolates the crop; LDO isolates the disease.",
     11, True, NAVY, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.60, 11.9, 0.25,
     "Data: PlantSeg (Wei et al. 2026). The recipe is held constant so the architecture is the variable under test.",
     9, False, GRAY, italic=True)
footer(s, 7)
notes(s, "I use PlantSeg: 7,774 field images with expert masks. I remove 328 near-duplicates with a two-stage hash and pixel check, then filter diseases with fewer than 50 images. That leaves 5,868 images, 23 crops and 58 classes. Four architectures are trained under one fixed recipe, so the architecture is the only variable. The primary protocol is leave-one-crop-out on 14 crops; the secondary is leave-one-disease-out on 58 disease folds, of which 49 are clean disease-shift folds. I report foreground Dice and IoU, MAE, R² and CCC, against a crop-mean baseline.")


# ---------------------------------------------------------------- 8 in-domain
s = prs.slides.add_slide(BLANK)
frame(s, "Results (1/4)", "On seen crops, both jobs work.")
data = [
    ["Model", "Fg Dice", "mIoU", "MAE", "R²"],
    ["U-Net / ResNet-34", "0.738", "0.314", "0.076", "0.662"],
    ["DeepLabV3+ / ResNet-50", "0.771", "0.405", "0.076", "0.648"],
    ["SegFormer / MiT-B2", "0.808", "0.470", "0.066", "0.706"],
    ["ConvNeXt-B", "0.813", "0.492", "0.055", "0.784"],
]
tbl_shape = s.shapes.add_table(5, 5, Inches(0.72), Inches(1.92), Inches(7.25), Inches(2.85))
tbl = tbl_shape.table
for r in range(5):
    for c in range(5):
        cell = tbl.cell(r, c)
        cell.text = data[r][c]
        cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in p.runs:
                run.font.name = FONT
                run.font.size = Pt(13 if r else 12)
                run.font.bold = (r == 0)
                run.font.color.rgb = WHITE if r == 0 else NAVY if c == 0 else GRAY
        if r == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        elif r % 2 == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT
        else:
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
for c, w in enumerate([3.05, 1.02, 0.92, 0.92, 0.92]):
    tbl.columns[c].width = Inches(w)
for i, (big, small, col) in enumerate([
    ("0.74–0.81", "foreground Dice", BLUE),
    ("0.65–0.78", "severity R²", TEAL),
    ("0.36", "trivial all-diseased Dice", AMBER),
]):
    y = 1.95 + i * 1.02
    card(s, 8.35, y, 4.30, 0.86, LIGHT, MID)
    text(s, 8.52, y + 0.10, 1.60, 0.34, big, 17, True, col)
    text(s, 10.10, y + 0.14, 2.40, 0.55, small, 11, False, GRAY)
text(s, 0.72, 5.02, 11.9, 0.62,
     "Localisation follows capacity, and the overlap is genuine: a model that marks every pixel diseased reaches only Dice 0.36.",
     13, False, GRAY)
text(s, 0.72, 5.78, 11.9, 0.55,
     "This is the reference point. The next question is what survives a crop the model has never seen.",
     15, True, NAVY)
footer(s, 8)
notes(s, "On crops the model has seen, both jobs work. Dice is 0.74–0.81, R² is 0.65–0.78. Localisation follows capacity: U-Net is weakest, ConvNeXt-B strongest. Severity does not: U-Net's R² is slightly above DeepLabV3+'s, so only the two larger models separate clearly. A trivial predictor that labels every pixel diseased reaches only Dice 0.36, so the overlap is real. This is the reference point. Any later failure is a failure of generalisation, not an inability to fit the task.")


# ---------------------------------------------------------------- 9 headline
s = prs.slides.add_slide(BLANK)
frame(s, "Results (2/4)", "Localisation survives. Severity does not.")
cards9 = [
    ("Dice", "0.755 → 0.656", "a few points of overlap lost", BLUE),
    ("Severity R²", "0.484 → 0.163", "the number stops tracking the truth", RED),
    ("Below baseline", "4 / 14", "crops worse than the crop mean", AMBER),
]
for i, (head, big, note, col) in enumerate(cards9):
    y = 1.85 + i * 1.20
    card(s, 0.72, y, 5.55, 1.05, LIGHT, MID)
    text(s, 0.92, y + 0.12, 1.55, 0.30, head, 12, True, col)
    text(s, 2.30, y + 0.06, 2.10, 0.50, big, 20, True, NAVY)
    text(s, 4.50, y + 0.16, 1.65, 0.75, note, 9.5, False, GRAY, spacing=0.98)
image(s, ASSETS / "shift_ladder_paired.png", 6.55, 1.90, 6.10)
text(s, 6.55, 4.72, 6.10, 0.55,
     "Like-for-like: in-domain, crop shift and disease shift. Dice holds; severity collapses.",
     10, False, GRAY, italic=True)
box = card(s, 0.72, 5.45, 11.93, 1.05, RGBColor(0xFD, 0xEC, 0xEA), RED)
text(s, 1.00, 5.57, 11.35, 0.80,
     "A mask-only report would look successful. The number beside it would be misleading.",
     18, True, RED, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 9)
notes(s, "Now hold out a whole crop. On the 14 crops scored both ways, localisation drops from 0.755 to 0.656—a modest loss. Severity drops from R² 0.484 to 0.163. Those are paired drops of 0.098 and 0.321. On four of the fourteen crops, the model is worse than simply predicting that crop's average severity. That is the headline: a mask-only report would look successful, while the number beside it would be misleading. The two outputs must be evaluated separately.")


# ---------------------------------------------------------------- 10 mechanism
s = prs.slides.add_slide(BLANK)
frame(s, "Results (3/4)", "The scalar is compressed, not offset.")
image(s, ASSETS / "qual_zucchini_panels.png", 0.72, 2.02, 6.35)
for lx, lab in [(0.95, "Input"), (3.02, "Ground truth"), (5.10, "Prediction")]:
    text(s, lx, 1.74, 2.05, 0.22, lab, 9, True, GRAY, PP_ALIGN.CENTER)
text(s, 0.72, 4.38, 6.35, 0.55,
     "Zucchini: Dice 0.917, but severity 0.729 → 0.859. The mask is close; the scalar is not.",
     10, False, GRAY, italic=True)
data10 = [
    ["GT band", "Dice", "Bias", "MAE"],
    ["Near-zero", "0.31", "+0.037", "0.038"],
    ["Low 1–5%", "0.45", "+0.032", "0.045"],
    ["Mild 5–20%", "0.53", "−0.001", "0.069"],
    ["High >20%", "0.68", "−0.090", "0.158"],
]
tbl_shape = s.shapes.add_table(5, 4, Inches(7.35), Inches(1.90), Inches(5.25), Inches(2.15))
tbl = tbl_shape.table
for r in range(5):
    for c in range(4):
        cell = tbl.cell(r, c)
        cell.text = data10[r][c]
        cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05)
        cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in p.runs:
                run.font.name = FONT
                run.font.size = Pt(10.5 if r else 10)
                run.font.bold = (r == 0)
                run.font.color.rgb = WHITE if r == 0 else NAVY if c == 0 else GRAY
        if r == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        elif r % 2 == 0:
            cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT
        else:
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE
for c, w in enumerate([1.55, 0.95, 1.05, 0.95]):
    tbl.columns[c].width = Inches(w)
text(s, 7.35, 4.12, 5.25, 0.85,
     "Low severities are over-predicted; high severities are under-predicted. The regression slope is 0.59–0.68.",
     10.5, False, GRAY, spacing=1.0)
text(s, 7.35, 4.86, 5.25, 0.30,
     "The high-severity band carries the largest error: bias −0.090, MAE 0.158.",
     9.5, True, AMBER)
box = card(s, 0.72, 5.25, 11.93, 1.10, RGBColor(0xE6, 0xF2, 0xF7), TEAL)
text(s, 1.00, 5.36, 11.35, 0.88,
     "The identity explains the direction: bias = (FP − FN)/N. ρ = +0.962 and 72/72 sign agreement confirm the arithmetic, not an independent effect.",
     14, True, TEAL, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.55, 11.9, 0.25,
     "Table 5.5. The corpus has no zero-severity images; near-zero is the lowest band.",
     8, False, GRAY)
footer(s, 10)
notes(s, "The failure is not a constant offset. If it were, a calibration step would fix it. The severity scores are compressed toward the mean: low severities are over-predicted, high severities under-predicted. This Zucchini case has Dice 0.917—the mask is close—but severity is 0.729 against a true 0.859. The high-severity band carries the largest error: bias −0.090 and MAE 0.158. The bias is exactly false-positive minus false-negative pixels divided by image area. Across 72 folds, the observed correlation of +0.962 and the 72-of-72 sign agreement confirm that arithmetic; they are not independent evidence of a causal effect.")


# ---------------------------------------------------------------- 11 what helps
s = prs.slides.add_slide(BLANK)
frame(s, "Results (4/4)", "Capacity helps. Augmentation does not. Pretraining matters. Uncertainty triages.")
cards11 = [
    ("Capacity", "0.163 → 0.347", "ConvNeXt-B lifts every crop and removes the negative folds, but does not close the gap.", BLUE),
    ("Augmentation", "A0 > A1 > A2", "0.346 / 0.273 / 0.210. More visual variation hurt here; do not assume it helps.", RED),
    ("Pretraining", "T1 0.210 · T0 −1.610", "Under a matched budget, the from-scratch model never reaches the pretrained arm.", AMBER),
    ("Uncertainty", "AUROC 0.66–0.70", "1.7× enrichment at 5% review; 23% cut in retained-image MAE at 50%, against 0% for random and 75–78% for an oracle. A triage tool, not a solution.", GREEN),
]
for i, (head, big, note, col) in enumerate(cards11):
    x = 0.72 + (i % 2) * 6.05
    y = 1.90 + (i // 2) * 2.25
    card(s, x, y, 5.85, 2.00, LIGHT, MID)
    text(s, x + 0.22, y + 0.12, 5.4, 0.30, head, 14, True, col)
    text(s, x + 0.22, y + 0.48, 5.35, 0.42, big, 21, True, NAVY)
    text(s, x + 0.22, y + 1.02, 5.40, 0.85, note, 11, False, GRAY, spacing=1.0)
box = card(s, 0.72, 6.25, 11.93, 0.62, PALE, GREEN)
text(s, 1.00, 6.33, 11.35, 0.45,
     "No single lever fixes severity. The honest answer is validation on the deployment crop, not a bigger model.",
     13, True, GREEN, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 11)
notes(s, "What helps? Capacity helps: ConvNeXt-B lifts the cross-crop R² from 0.163 to 0.347 and removes the negative folds, but it does not close the gap. Augmentation did not help in this setup: A0 beats A1 beats A2, though the ablation is a single-seed screen and A2 is the weakest rung used in the headline. Pretraining matters under a matched budget: the from-scratch model has a negative R² in-domain and −1.61 cross-crop. Uncertainty gives a moderate triage signal: AUROC 0.66–0.70, 1.7× enrichment at a 5% review budget, and a 23% cut in retained-image MAE at 50%, against 0% for random and 75–78% for an oracle. It is a triage tool, not a solution.")


# ---------------------------------------------------------------- 12 conclusion
s = prs.slides.add_slide(BLANK)
frame(s, "Conclusion", "The mask travels. The number does not.")
text(s, 0.72, 1.85, 6.1, 0.32, "Answers", 15, True, BLUE)
answers = [
    ("RQ1", "Localisation transfers on average: Dice 0.755 → 0.656, weakest on small lesions."),
    ("RQ2", "Severity does not: R² 0.484 → 0.163, compressed toward the mean."),
    ("RQ3", "Capacity helps; augmentation does not; pretraining matters."),
    ("RQ4", "Uncertainty gives a moderate referral signal, not a solution."),
]
for i, (tag, body) in enumerate(answers):
    y = 2.22 + i * 0.82
    text(s, 0.72, y, 0.70, 0.28, tag, 12, True, BLUE)
    text(s, 1.42, y - 0.03, 5.30, 0.72, body, 12.5, False, GRAY, spacing=1.0)
text(s, 7.05, 1.85, 5.4, 0.32, "Contribution", 15, True, TEAL)
bullets(s, 7.05, 2.25, 5.40, 2.9, [
    "A cleaned PlantSeg corpus (5,868 images) and a controlled four-arm comparison.",
    "The separation of localisation from severity, with a stratified mechanism.",
    "A formal crop-mean baseline and an uncertainty referral analysis.",
    "A reproducible protocol: frozen splits, fixed recipe and fold-level statistics.",
], 12.5, GRAY, 10)
box = card(s, 0.72, 5.60, 11.93, 0.95, PALE, GREEN)
text(s, 1.00, 5.70, 11.35, 0.75,
     "Objectives 1–5 met. Objective 6 (uncertainty referral) met in part: the signal is real but moderate and uneven across crops.",
     14, True, GREEN, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.65, 11.9, 0.25,
     "The contribution is the combination: corpus, controlled comparison, mechanism and referral.",
     9, False, GRAY, italic=True)
footer(s, 12)
notes(s, "So the answers are: RQ1, localisation transfers on average, but it is weakest on small lesions. RQ2, severity does not; it is compressed toward the mean. RQ3, capacity helps, augmentation did not help in this setup, pretraining matters. RQ4, uncertainty gives a moderate referral signal. The contribution is the cleaned corpus, the controlled four-arm comparison, the separation of localisation from severity, the mechanism, and the referral analysis. Five objectives are met; the sixth is partly met.")


# ---------------------------------------------------------------- 13 reflection
s = prs.slides.add_slide(BLANK)
frame(s, "Reflection and recommendations", "Next steps and lessons learned.")
cols13 = [
    ("Limitations", [
        "Severity is image-relative, not leaf area or yield.",
        "Main sweeps use one seed; nine disease folds are crop-and-disease holdouts.",
        "E5 test sets include 339 below-support images; the pattern survives filtering.",
        "Framing cannot be fully separated without leaf masks.",
    ], AMBER),
    ("Future work", [
        "A causal mask intervention, not another correlation.",
        "Leaf-relative severity.",
        "Domain adaptation and external crop validation.",
        "A pre-registered external test set.",
    ], BLUE),
    ("For practice", [
        "Validate on the deployment crop, not a cross-crop average.",
        "Report severity in bands, not a precise number.",
        "Use uncertainty to triage, not to certify.",
        "Report the validation crop and the expected error band.",
    ], GREEN),
]
for i, (head, items, col) in enumerate(cols13):
    x = 0.72 + i * 4.02
    card(s, x, 1.90, 3.78, 3.05, LIGHT, MID)
    text(s, x + 0.22, 2.05, 3.35, 0.34, head, 15, True, col)
    bullets(s, x + 0.22, 2.50, 3.32, 2.30, items, 11, GRAY, 7)
box = card(s, 0.72, 5.30, 11.93, 0.95, NAVY, NAVY)
text(s, 1.00, 5.40, 11.35, 0.75,
     "Severity is the quantity that changes a decision. It deserves its own validation.",
     18, True, WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.72, 6.42, 11.9, 0.22, "Thank you.", 10, False, GRAY)
footer(s, 13)
notes(s, "The limitations are real: severity is an image-relative proxy, not leaf area; the main sweeps use one seed; nine disease folds are crop-and-disease holdouts; and the E5 test sets include 339 below-support images, which I document. What I would do next: a causal mask intervention, leaf-relative severity, and external crop validation. For practice: validate on the deployment crop, report severity in bands rather than a precise number, and use uncertainty to triage. The biggest lesson for me was that evaluation design matters more than model choice. I would freeze the evaluation protocol earlier and run the disease-shift sweep before the augmentation screen, because that would have made the like-for-like comparison the organising principle from the start. Severity is the quantity that changes a decision; it deserves its own validation. Thank you.")


prs.core_properties.title = "Cross-Crop Generalisation of Deep Segmentation for Plant-Disease Localisation and Severity Estimation"
prs.core_properties.author = "Syed Abdul Raafay"
prs.core_properties.subject = "MSc Research Project — final video presentation"
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"wrote {OUT}  slides={len(prs.slides)}")
