// Supervisor one-page handout
// Build:  bash docs/build_handout.sh
#set page(paper: "a4", margin: (x: 14mm, y: 12mm), fill: white)
#set text(font: "Helvetica", size: 8.6pt)
#set par(leading: 0.5em)

#let accent = rgb("#2F5C99")
#let red = rgb("#C0433B")
#let muted = rgb("#666666")
#let h(t) = { text(size: 10.5pt, weight: "bold", fill: accent)[#t]; v(0.04in) }

#align(center)[
  #text(size: 12.5pt, weight: "bold", fill: accent)[Cross-Crop Generalisation of Deep Segmentation Models for Plant-Disease Localisation and Severity Proxying in the Wild]
  #v(0.03in)
  #text(size: 9pt, fill: muted)[Progress update --- one-page summary · 3 October 2026]
]
#v(0.07in)

#block(fill: rgb("#EEF3F9"), inset: 7pt, radius: 3pt, width: 100%)[
  *Finding.* On a crop the model has never seen, it still *finds* disease, but it can no longer say *how bad* it is. The error is systematic (always the same direction) and depends on the crop. A stronger model improves the *ordering* of severities, but not the systematic under-reporting.
]

#v(0.05in)
#text(size: 8.2pt)[
  *Data.* PlantSeg reuses the same web photo under different labels. I removed duplicates (fingerprint *dHash* + pixel check *MAD ≤ 1*) → 328 removed, *7,446* left; then kept crops with *≥ 2 diseases* of *≥ 50 images* and diseases with *≥ 50 images* → *14 crops, 58 classes*.
]

#v(0.09in)
#h[The experiments, in plain words]
#grid(
  columns: (1fr, 1fr), gutter: 12pt,
  [#table(columns: (auto, 1fr, auto), inset: 3pt, align: (left, left, left),
    [*ID*], [*What it does*], [*Status*],
    [E1--E4], [four models on the same crops], [done],
    [E5], [hold out one whole crop (14)], [done],
    [E6], [same, stronger model (9)], [done],
    [E7], [oracle control, no training], [done],
    [E8], [hold out one disease], [*running*],
  )],
  [#table(columns: (auto, 1fr, auto), inset: 3pt, align: (left, left, left),
    [*ID*], [*What it does*], [*Status*],
    [E9], [test random image changes], [next],
    [E10], [pretrained vs from scratch], [next],
    [E11], [pretrain on plant images], [next],
    [E12], [model flags unsure cases], [next],
    [], [], [],
  )],
)

#v(0.09in)
#h[RQ1 & RQ2 --- in-domain (four models, 1,153 test images)]
#table(
  columns: (auto, auto, auto, auto, auto), inset: 3.4pt,
  align: (left, right, right, right, right),
  [*model*], [*fg Dice*], [*mIoU*], [*MAE*], [*R²*],
  [U-Net / R34],        [0.738], [0.314], [0.076], [0.662],
  [DeepLabV3+ / R50],   [0.771], [0.405], [0.076], [0.648],
  [SegFormer / MiT-B2], [0.808], [0.470], [0.066], [0.706],
  [ConvNeXt-B],         [0.813], [0.492], [0.055], [0.784],
)
#text(size: 8.2pt, fill: muted)[Finding the disease (RQ1) and estimating its severity (RQ2) both work when the crop was seen in training.]

#v(0.09in)
#grid(
  columns: (1fr, 1fr), gutter: 14pt,
  [
    #h[Cross-crop (RQ3): same crops vs new crop]
    #table(
      columns: (1.5fr, auto, auto, auto), inset: 4pt,
      align: (left, right, right, right),
      [*split*], [*fg Dice*], [*MAE*], [*R²*],
      [same crops (E2)], [0.771], [0.076], [0.648],
      [new crop (E5, 14)], [0.654], [0.103], [*0.128*],
      [new crop (E6, 9)], [0.715], [0.085], [*0.347*],
    )
    #v(0.05in)
    - *Crop-dependent.* 4 of 14 crops are worse than guessing the average (Garlic, Zucchini, Wheat, Grape).
    - *Clear association.* Whether the model over- or under-reports is predicted by how it segments; held in 23 of 23 runs.
    - *Stronger model.* ConvNeXt-B fixes all four failing crops, but not the systematic under-reporting.
    - *Controls.* Zucchini and Grape are just hard crops; disease-only shift is much milder (R² 0.45 vs 0.13).
  ],
  [
    #h[Per-crop, new-crop test (DeepLabV3+/R50)]
    #table(
      columns: (auto, auto, auto, auto), inset: 3.2pt,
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
    #text(size: 8.2pt, fill: muted)[Red = worse than the crop average. Under ConvNeXt-B (E6) all four red crops turn positive.]
  ],
)

#v(0.06in)
#h[What I would not yet claim]
- *Two models, not many.* The new-crop test covers DeepLabV3+/R50 (14 crops) and ConvNeXt-B (9 crops); both agree.

#v(0.06in)
#h[Plan]
- *Running:* the disease hold-out (E8) --- one disease removed at a time, its crop still seen.
- *Next, in order:* E9 (do random image changes help?) → E10 (pretrained vs from scratch) → E11 (pretrain on plant images) → E12 (model flags its own unsure cases).
- For E12 I will retrain the main cross-crop model (E5) and run E12 on it.
