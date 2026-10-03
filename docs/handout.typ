// Supervisor one-page handout — PlantSeg-Xfer
// Build:  bash docs/build_handout.sh
#set page(paper: "a4", margin: (x: 15mm, y: 13mm), fill: white)
#set text(font: "Helvetica", size: 8.8pt)
#set par(leading: 0.5em)

#let accent = rgb("#2F5C99")
#let red = rgb("#C0433B")
#let muted = rgb("#666666")
#let h(t) = { text(size: 10.5pt, weight: "bold", fill: accent)[#t]; v(0.04in) }

#align(center)[
  #text(size: 15pt, weight: "bold", fill: accent)[Cross-Crop Generalisation of Disease Severity Estimation]
  #v(0.04in)
  #text(size: 9pt, fill: muted)[PlantSeg-Xfer --- one-page summary · 3 October 2026]
]
#v(0.10in)

#block(fill: rgb("#EEF3F9"), inset: 8pt, radius: 3pt, width: 100%)[
  *Finding.* Cross-crop generalisation preserves lesion detection but breaks severity *calibration* --- systematically, and in a crop-dependent way. On a crop the model has never seen, it still finds disease, but it can no longer say how severe it is. A stronger backbone improves the *ranking*; it does not fix the *directional bias*.
]

#v(0.12in)
#grid(
  columns: (1fr, 1fr),
  gutter: 14pt,
  [
    #h[In-domain vs LOCO]
    #table(
      columns: (1.5fr, auto, auto, auto), inset: 4pt,
      align: (left, right, right, right),
      [*split*], [*fg Dice*], [*MAE*], [*R²*],
      [in-domain (E2)], [0.771], [0.076], [0.648],
      [LOCO (E4, 14 folds)], [0.654], [0.103], [*0.128*],
      [LOCO (E13, 9 folds)], [0.715], [0.085], [*0.347*],
    )
    #v(0.05in)
    #text(size: 8.3pt, fill: muted)[A stronger backbone halves the severity loss (R² 0.13 → 0.35) but does not close it. Severity ranking, not segmentation, is what collapses.]
    #v(0.12in)
    #h[Findings]
    - *Bimodal.* On DeepLabV3+/R50, R² spans −0.71 to +0.76; *4 of 14 crops are negative* (worse than the mean).
    - *Rescued by capacity.* ConvNeXt-B turns *all four* negative folds positive; LOCO R² 0.13 → 0.35 (9 shared crops).
    - *Not fixed by capacity.* The *directional* bias does not shrink --- on Wheat it worsens (−0.05 → −0.08).
    - *Mechanistic.* Precision/recall asymmetry predicts the bias sign in *23/23* folds (r = +0.95).
    - *Architecture-invariant.* Which classes are hard is stable across four architectures (ρ = 0.88–0.89).
  ],
  [
    #h[Per-crop LOCO (DeepLabV3+/R50)]
    #table(
      columns: (auto, auto, auto, auto), inset: 3.4pt,
      align: (left, right, right, right),
      [*crop*], [*Dice*], [*R²*], [*bias*],
      [Cucumber], [0.740], [0.35], [+0.04],
      [Soybean], [0.732], [0.19], [−0.12],
      [Corn], [0.723], [0.54], [−0.03],
      [Coffee], [0.711], [0.76], [−0.03],
      [Potato], [0.708], [0.11], [+0.02],
      [Peach], [0.685], [0.40], [−0.06],
      [Zucchini], [0.661], [#text(fill: red)[−0.34]], [+0.08],
      [Apple], [0.661], [0.33], [−0.00],
      [Tomato], [0.623], [0.14], [−0.01],
      [Garlic], [0.599], [#text(fill: red)[−0.71]], [+0.03],
      [Grape], [0.598], [#text(fill: red)[−0.06]], [−0.08],
      [Citrus], [0.595], [0.21], [−0.02],
      [Banana], [0.573], [0.17], [−0.13],
      [Wheat], [0.542], [#text(fill: red)[−0.30]], [−0.05],
    )
    #v(0.05in)
    #text(size: 8.3pt, fill: muted)[Red = severity output worse than the crop mean. Note Wheat: the *largest* held-out crop, and the worst segmented. Under ConvNeXt-B (E13) all four red crops turn positive.]
  ],
)

#v(0.10in)
#h[What I would not yet claim]
- *Two backbones, not a model zoo.* LOCO covers DeepLabV3+/R50 (14 folds) and ConvNeXt-B (9 folds), and both agree; SegFormer and SAM remain in-domain only.
- *No oracle control yet.* E4c (train *on* the held-out crop) separates "distribution shift" from "intrinsically hard crop".
- *One seed* for the main sweep; E5s replicates the key comparison over three seeds.
- *Known reporting bug:* per-class mIoU is meaningless on LOCO (unseen classes dilute it); foreground and severity metrics are unaffected.

#v(0.10in)
#h[Next steps and decisions]
#grid(
  columns: (1fr, 1fr), gutter: 14pt,
  [*Queued (Core):* E4c oracle · E5 / E5s · E4d leave-one-disease-out · E7.],
  [
    + Priority now that E13 is complete: oracle control, or the augmentation / seed ladders?
    + Scope: Core sufficient, or commit to Recommended (E10 SegFormer, E11 SAM-B + LoRA)?
    + Approve the pre-registration amendment for the shuffled-split control?
  ],
)
