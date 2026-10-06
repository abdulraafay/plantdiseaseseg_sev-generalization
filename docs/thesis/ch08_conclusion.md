# Chapter 8 — Conclusion and Future Work

## 8.1 Summary

This thesis set out to test whether a plant-disease segmentation model that
localises disease well on crops it was trained on can be trusted to report *how
much* of a new crop is diseased. The answer is a qualified no.

After removing near-duplicate images from the scraped PlantSeg dataset and
filtering to crops and diseases with sufficient support, four architectures were
trained under a common recipe. In-domain, they localise disease well
(foreground Dice 0.74–0.81) and estimate the severity proxy reliably
(R² 0.65–0.78). Under leave-one-crop-out cross-validation, localisation
degrades only modestly (foreground Dice 0.77 → 0.65) while the severity proxy
degrades severely (R² 0.65 → 0.13), and on four of fourteen crops the model is
worse than predicting that crop's mean severity.

The degradation is not a constant offset — a constant could be calibrated away,
whereas here the model's R² goes negative. It is strongly associated with
segmentation error rather than with an image-level bias. Holding out a disease
while keeping its crop is far milder (R² ≈ 0.45), which points to the unseen
crop's appearance, rather than the unseen disease, as the principal driver. A
stronger backbone (ConvNeXt-B) removes the negative-R² cases and lifts every
crop, but does not eliminate the systematic under-reporting.

Because the failure is uneven across crops, uncertainty-based referral was
tested as a safeguard. It gives a moderate, architecture-robust signal
(AUROC ≈ 0.66–0.70) and a practical triage benefit — reviewing the most-uncertain
5% of images yields roughly 1.7× enrichment, and a 50% review budget cuts
severity MAE by about 23%. A single deterministic pass performs as well as
Monte-Carlo dropout.

## 8.2 Contributions restated

1. A duplicate-cleaned, support-filtered version of the PlantSeg dataset
   (14 crops, 58 disease classes) with a documented two-stage duplicate test.
2. A controlled in-domain and cross-crop comparison of four architectures.
3. The finding that cross-crop deployment preserves localisation but breaks the
   severity proxy, with a formal baseline showing four crops fall below a
   trivial predictor.
4. Controls that separate intrinsic crop difficulty from unseen-crop difficulty,
   plus an augmentation ablation.
5. An evaluation of uncertainty-based referral for this failure mode.

## 8.3 Future work

- **Causation.** Replace the observational segmentation-to-severity link with an
  intervention: corrupt the mask in a controlled way and measure the induced
  severity error, to test the causal claim directly.
- **Calibration and mitigation.** Test whether severity can be recovered by
  recalibrating per crop, or by predicting severity from features explicitly
  conditioned on the crop's appearance.
- **Leaf-relative severity.** Move from an image-relative proxy to a
  leaf-area-normalised severity, which is closer to the agronomic quantity and
  would require leaf segmentation as an intermediate step.
- **More seeds.** A variance decomposition over seeds, to separate
  configuration variance from crop variance.
- **Domain adaptation.** Given that the unseen crop's appearance is the main
  driver, test unsupervised or few-shot adaptation using a handful of images
  from the target crop.
