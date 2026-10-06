// Supervisor progress update
// Build:  bash docs/build_slides.sh
#set page(width: 13.333in, height: 7.5in, margin: (x: 0.75in, y: 0.45in), fill: white)
#set text(font: "Helvetica", size: 17pt)
#set par(leading: 0.65em)

#let accent = rgb("#2F5C99")
#let muted = rgb("#6B6B6B")
#let stitle(t) = {
  text(size: 26pt, weight: "bold", fill: accent)[#t]
  v(0.13in)
}
#let note(t) = text(size: 12.5pt, fill: muted)[#t]
// figure slide: image sized by HEIGHT so it can never overflow the page
#let figslide(title, file, h, caption) = {
  stitle(title)
  align(center)[#image(file, height: h)]
  v(0.06in)
  note(caption)
  pagebreak()
}

// ---------------------------------------------------------------- 1 title
#align(center + horizon)[
  #text(size: 26pt, weight: "bold", fill: accent)[Cross-Crop Generalisation of Deep Segmentation Models for Plant-Disease Localisation and Severity Proxying in the Wild]
  #v(0.35in)
  #text(size: 20pt)[Progress update]
  #v(0.2in)
  #text(size: 15pt, fill: muted)[3 October 2026]
]
#pagebreak()

// ---------------------------------------------------------------- 2 task
#stitle[The task]
- Segment *which disease, and where*, in a leaf image; then read off a *severity number* --- the share of the image's pixels that are diseased (*diseased pixels ÷ total pixels*). It is an image-relative *proxy*, not a true leaf-area measurement.
- Grouped multi-class formulation: 58 disease classes + background, organised by crop.
#v(0.1in)
#note[7,446 images after de-duplication · 14 crops · one segmentation model (58 disease classes + background); severity is read off the predicted diseased-pixel share.]
#v(0.3in)
*The question that matters (RQ3):* when the model meets a crop it has *never seen in training*, does severity estimation still work --- or does it quietly break?

#pagebreak()

// ---------------------------------------------------------------- 3 data
#stitle[The data --- how I trimmed it]
- PlantSeg is *scraped from the web*, so the *same photo* is reused under different labels.
- *Duplicates removed:* match image fingerprints (a 64-bit *dHash*), then confirm with a pixel-level difference check (*MAD ≤ 1*) → *328 images removed*, 7,446 left.
- *Crop rule:* keep only crops with *≥ 2 diseases* of *≥ 50 images* each → *14 crops*.
- *Disease rule:* keep only diseases with *≥ 50 images* → *58 disease classes*.
#v(0.2in)
#note[Final set: 7,446 images · 14 crops · 58 disease classes. Everything is trained and tested on this trimmed set.]

#pagebreak()

// ---------------------------------------------------------------- 4 protocol
#stitle[Why leave-one-crop-out]
- A random split lets the model memorise a crop's *appearance* and its *severity distribution* --- it flatters the model.
- *LOCO:* hold out one entire crop; train on the other 13. Repeat for all 14 crops.
- The checkpoint is chosen on *training-domain validation only* --- the held-out crop is never touched until scoring.
#v(0.1in)
#note[This is the clean, pre-registered test of cross-crop generalisation. It is the protocol the whole result rests on.]
#v(0.3in)
*14 folds* · every fold scores on *all* images of its held-out crop · foreground (binary) Dice/IoU + severity MAE/R².

#pagebreak()

// ---------------------------------------------------------------- 4 status
#stitle[The experiments, in plain words]
#table(
  columns: (auto, 1fr, auto),
  inset: 7pt,
  align: (left, left, left),
  [*ID*], [*What it does*], [*Status*],
  [E1--E4], [four models trained and tested on the same crops], [*done*],
  [E5], [hold out one whole crop at a time (14 crops) --- the main cross-crop test], [*done*],
  [E6], [the same test with a stronger model, on 9 crops], [*done*],
  [E7], ["oracle" control: model also trained on the crop (no extra training)], [*done*],
  [E8], [hold out one disease at a time, its crop still seen (LDO)], [*running*],
  [E9], [test whether random image changes (augmentation) help], [*next*],
  [E10], [pretrained vs from-scratch training], [*next*],
  [E11], [pretrain on plant images first], [*next*],
  [E12], [let the model flag its own unsure cases (referral)], [*next*],
)
#v(0.25in)
#note[Every number is reproducible from the saved run files.]

#pagebreak()

// ---------------------------------------------------------------- 5 RQ1 + RQ2
#stitle[RQ1 & RQ2 --- in-domain: both work]
#table(
  columns: (auto, auto, auto, auto, auto),
  inset: 6pt,
  align: (left, right, right, right, right),
  [*model*], [*fg Dice*], [*mIoU*], [*MAE*], [*R²*],
  [U-Net / R34],        [0.738], [0.314], [0.076], [0.662],
  [DeepLabV3+ / R50],   [0.771], [0.405], [0.076], [0.648],
  [SegFormer / MiT-B2], [0.808], [0.470], [0.066], [0.706],
  [ConvNeXt-B],         [0.813], [0.492], [0.055], [0.784],
)
#v(0.12in)
#text(size: 15pt)[
  *RQ1 (finding the disease):* fg Dice *0.74--0.81*, mIoU *0.31--0.49* --- good overlap with the true disease area.\
  *RQ2 (how bad it is):* MAE *0.055--0.076*, R² *0.65--0.78* --- severity numbers are reliable.\
  Four models, one recipe, on crops they had seen. The real test is a crop never seen before (RQ3).
]
#pagebreak()

// ---------------------------------------------------------------- 6 headline
#figslide("RQ3 --- the model still finds disease, but the severity number breaks", "figures/fig03_in_domain_vs_loco.png", 3.7in, [
  Finding the disease degrades gently (fg Dice 0.77 → 0.65). The severity *ordering* (which leaf is worse) collapses: R² 0.65 → 0.13. A stronger model lifts it to 0.35, still below the 0.78 seen on known crops.])

// ---------------------------------------------------------------- 7 per crop
#figslide("RQ3 --- the damage depends on the crop", "figures/fig04_per_crop_loco.png", 4.5in, [
  Four of fourteen crops have *negative* R² (Garlic −0.71, Zucchini −0.34, Wheat −0.30, Grape −0.06): worse than guessing the crop's average severity. An average would hide this.])

// ---------------------------------------------------------------- 8 mechanism
#figslide("RQ3 --- the failure has a clear mechanism", "figures/fig05_precision_recall_bias.png", 4.6in, [
  Whether the model over- or under-reports severity is predicted by *how it segments*: when it misses disease pixels, it under-reports. This held in *23 of 23 runs* (r = +0.95) --- systematic, not random.])

// ---------------------------------------------------------------- 9 calibration
#figslide("RQ3 --- what it looks like per image", "figures/fig06_calibration.png", 4.4in, [
  Left: a crop that works --- points follow the diagonal. Right: Wheat --- predictions cluster low and flat, so severity is both wrong and uninformative. Deployed on a new crop, this model would systematically under-report disease.])

// ---------------------------------------------------------------- 10 invariance
#figslide("Is this specific to one model?", "figures/fig07_class_difficulty_invariance.png", 3.8in, [
  Which classes are hard is the same for every model (Spearman ρ = 0.88–0.89 across U-Net, SegFormer, ConvNeXt). E6 tests the same for the cross-crop test.])

// ---------------------------------------------------------------- 11 rescue
#figslide("A stronger model fixes the ordering, not the under-reporting", "figures/fig08_backbone_rescue.png", 4.5in, [
  On the 9 shared crops, ConvNeXt-B turns *all four* failing crops positive (Garlic −0.71 → +0.23, Zucchini −0.34 → 0.00, Wheat −0.30 → +0.07, Grape −0.06 → +0.11). But the systematic under-reporting stays --- on Wheat it gets worse.])

// ---------------------------------------------------------------- 12 caveats
#stitle[Scope and controls]
#set text(size: 16pt)
- *Two models, not many.* The cross-crop test covers DeepLabV3+/R50 (14 crops) and ConvNeXt-B (9 crops); both agree. SegFormer is tested on known crops only.
- *Oracle control done.* Zucchini and Grape are just hard crops (the model fails even when trained on them); Garlic and Wheat fail specifically when the crop is new.

#pagebreak()

// ---------------------------------------------------------------- 13 next
#stitle[Plan]
#set text(size: 16pt)
*Running:* the disease hold-out (E8) --- one disease removed at a time, its crop still seen.
#v(0.16in)
*Next, in order:*
+ *E9* --- do random image changes (augmentation) help?
+ *E10* --- pretrained vs from-scratch training.
+ *E11* --- pretrain on plant images first.
+ *E12* --- let the model flag its own unsure cases. I will retrain the main cross-crop model (E5) and run E12 on it.
#v(0.25in)
#note[One-line summary: cross-crop generalisation keeps lesion detection but breaks severity calibration --- systematically, and depending on the crop. A stronger model fixes the ordering; it does not fix the systematic under-reporting.]
