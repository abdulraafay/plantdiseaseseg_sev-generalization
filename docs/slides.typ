// Supervisor progress update — PlantSeg-Xfer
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
  #text(size: 36pt, weight: "bold", fill: accent)[Cross-Crop Generalisation of Disease Severity Estimation]
  #v(0.35in)
  #text(size: 20pt)[Progress update --- PlantSeg-Xfer]
  #v(0.2in)
  #text(size: 15pt, fill: muted)[3 October 2026]
]
#pagebreak()

// ---------------------------------------------------------------- 2 task
#stitle[The task]
- Segment *which disease, and where*, in a leaf image; then turn that into a *severity number* (fraction of leaf affected).
- Grouped multi-class formulation: 58 disease classes + background, organised by crop.
#v(0.1in)
#note[7,446 images after de-duplication · 14 crops · two-head model: shared encoder, segmentation head + severity head.]
#v(0.3in)
*The question that matters (RQ3):* when the model meets a crop it has *never seen in training*, does severity estimation still work --- or does it quietly break?

#pagebreak()

// ---------------------------------------------------------------- 3 protocol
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
#stitle[Where we are]
#table(
  columns: (auto, 1fr, auto),
  inset: 7pt,
  align: (left, left, left),
  [*Block*], [*What it answers*], [*Status*],
  [E1 / E2 / E3 / E12], [in-domain baseline: U-Net, DeepLabV3+, SegFormer, ConvNeXt], [*done*],
  [E4], [14-fold LOCO on DeepLabV3+/R50 --- the headline], [*done*],
  [E13], [same LOCO on ConvNeXt-B, all 9 folds --- is the finding architecture-specific?], [*done*],
  [E4c], [oracle control: is a fold hard, or is it shift?], [next],
  [E5 / E5s], [augmentation and seed-variance ladders], [next],
  [E4d], [leave-one-disease-out --- the unconfounded test], [next],
)
#v(0.3in)
#note[Figures that follow are built from the frozen artefacts; every number is reproducible from the run JSONs.]

#pagebreak()

// ---------------------------------------------------------------- 5 RQ1
#figslide("RQ1 --- in-domain, it works", "figures/fig02_in_domain.png", 2.9in, [
  Four architectures, identical recipe. DeepLabV3+/R50 reaches fg Dice 0.77 and severity R² 0.65 --- a solid in-domain baseline. We now ask what survives a new crop.])

// ---------------------------------------------------------------- 6 headline
#figslide("RQ3 --- detection transfers, quantification does not", "figures/fig03_in_domain_vs_loco.png", 3.7in, [
  Segmentation degrades gracefully (fg Dice 0.77 → 0.65). Severity *ranking* collapses: R² 0.65 → 0.13, an 80% loss. A stronger backbone (ConvNeXt-B) lifts LOCO R² to 0.35 --- still far below the in-domain 0.78.])

// ---------------------------------------------------------------- 7 per crop
#figslide("RQ3 --- the gap is bimodal, not uniform", "figures/fig04_per_crop_loco.png", 4.5in, [
  Four of fourteen crops have *negative* R² (Garlic −0.71, Zucchini −0.34, Wheat −0.30, Grape −0.06): worse than predicting the crop's average severity. A single mean would hide this.])

// ---------------------------------------------------------------- 8 mechanism
#figslide("RQ3 --- the failure has an identifiable cause", "figures/fig05_precision_recall_bias.png", 4.6in, [
  The segmentation precision/recall asymmetry predicts the *sign* of the severity bias in *every* fold --- DeepLabV3+ and ConvNeXt-B alike (Pearson r = +0.95, 23/23). Conservative segmentation → under-reported severity. A mechanism, not noise.])

// ---------------------------------------------------------------- 9 calibration
#figslide("RQ3 --- what it looks like per image", "figures/fig06_calibration.png", 4.4in, [
  Left: a crop that works --- points follow the diagonal. Right: Wheat --- predictions cluster low and flat, so severity is both wrong and uninformative. Deployed on a new crop, this model would systematically under-report disease.])

// ---------------------------------------------------------------- 10 invariance
#figslide("Is any of this DeepLabV3+-specific?", "figures/fig07_class_difficulty_invariance.png", 3.8in, [
  Which classes are hard is an *architecture-invariant* property (Spearman ρ = 0.88–0.89 across U-Net, SegFormer, ConvNeXt). E13 now tests the same question for cross-crop generalisation.])

// ---------------------------------------------------------------- 11 rescue
#figslide("A stronger backbone rescues the ranking, not the bias", "figures/fig08_backbone_rescue.png", 4.5in, [
  On the 9 shared crops, ConvNeXt-B turns *all four* negative-R² folds positive (Garlic −0.71 → +0.23, Zucchini −0.34 → 0.00, Wheat −0.30 → +0.07, Grape −0.06 → +0.11), and detection improves in every crop. But the *directional* bias does not shrink --- on Wheat it gets worse.])

// ---------------------------------------------------------------- 12 caveats
#stitle[What I would not yet claim]
#set text(size: 16pt)
- *Two backbones, not a model zoo.* LOCO now covers DeepLabV3+/R50 (14 folds) and ConvNeXt-B (9 folds), and both agree. SegFormer and the SAM arm are still in-domain only.
- *No oracle control yet.* E4c (train *on* the held-out crop) is the run that separates "distribution shift" from "intrinsically hard crop". Without it, a negative-R² fold is suggestive, not conclusive.
- *One seed* for the main sweep --- the fold spread could be partly seed noise. E5s replicates the key comparison over three seeds.
- *A known reporting bug:* per-class mIoU is currently meaningless on LOCO (unseen classes dilute it). Foreground Dice/IoU and severity metrics are unaffected; the fix is scheduled.

#pagebreak()

// ---------------------------------------------------------------- 13 next
#stitle[Next steps --- and where I need your steer]
#set text(size: 16pt)
*Queued (Core):* E4c oracle · E5 / E5s · E4d leave-one-disease-out · E7.
#v(0.18in)
*Decisions I would like from you:*
+ Priority now that E13 is complete: the *oracle control* (E4c), or the *augmentation / seed ladders* (E5 / E5s)?
+ Scope: is the *Core* tier sufficient, or should we commit to *Recommended* (adds the SegFormer LOCO arm E10 and the SAM-B + LoRA arm E11)?
+ Approve the pre-registration *amendment* needed for the shuffled-split control?
#v(0.3in)
#note[One-line summary: cross-crop generalisation preserves lesion detection but breaks severity calibration --- systematically, and in a crop-dependent way. A stronger backbone fixes the ranking; it does not fix the directional bias.]
