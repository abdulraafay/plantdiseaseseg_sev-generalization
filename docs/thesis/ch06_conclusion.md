# Chapter 6 — Conclusions and Recommendations

## 6.1 Introduction

This chapter answers the research questions, states what the work contributes and
sets out what should be done next. It returns to the aim and objectives stated in
Chapter 1.

## 6.2 Discussion and Conclusion

This thesis set out to test whether a plant-disease segmentation model that
localises disease well on crops it was trained on can be trusted to report how
much of a new crop is diseased. The answer is a qualified no.

After near-duplicate images were removed from the scraped PlantSeg dataset and
diseases with insufficient support were filtered out, the corpus contained 23 crops
and 58 disease classes, of which 14 crops supported leave-one-crop-out evaluation.
Four architectures were trained on it under a common recipe. In-domain, they
localised disease well (foreground Dice 0.74–0.81) and estimated the severity proxy
reliably (R² 0.65–0.78). Under leave-one-crop-out cross-validation, localisation
degraded modestly, while the severity proxy degraded severely. The like-for-like
comparison uses the 14 crops scored both ways: foreground Dice fell from 0.755 to
0.656 and severity R² from 0.484 to 0.163, paired drops of 0.098 and 0.321. On four
of the fourteen held-out crops, the model was worse than predicting that crop's
mean severity. Localisation was weakest on small lesions, with band Dice 0.31–0.45
at near-zero or low severity against 0.68–0.71 at high severity.

The degradation was neither a constant offset nor a scaling error. The CCC
decomposition put the scale shift at 0.97–1.12 and the bias coefficient at
0.98–0.99, while precision fell from 0.84 to 0.64–0.70. Predictions were also
compressed toward the mean: mild disease was over-estimated and severe disease
under-estimated, with a regression slope of 0.59–0.68. The bias is exactly
false-positive minus false-negative pixels divided by image area. False positives
dominated at low severity and false negatives at high severity, and the dominant
term changed by crop. Holding out a disease while keeping its crop was no milder
once the comparison was made like-for-like, which points to the shift itself
rather than to the unseen crop's appearance alone as the driver. A stronger
backbone (ConvNeXt-B) removed the negative-R² cases and lifted every crop, but did
not close the gap entirely.

Because the failure was uneven across crops, uncertainty-based referral was tested
as a safeguard. It gave a moderate, architecture-robust signal (AUROC ≈ 0.66–0.70).
At a 5 % review budget, 69 % of referred images came from the unseen crop against a
40 % base rate, which is detection of crop shift rather than of the largest
severity errors. The direct test is risk–coverage: a 50 % review budget reduced the
severity MAE of the retained images by 23 % for ConvNeXt-B and 32 % for
DeepLabV3+ A0, against no reduction under random referral and about 75–78 % under
an oracle. A single deterministic pass performed as well as Monte-Carlo dropout.

Against the objectives set in Section 1.3, the position is as follows. A cleaned
corpus was built and documented (objective 1), and four architectures were
compared under one recipe (objective 2). Localisation was measured in-domain and
under crop and disease shift (objective 3, RQ1), and severity was measured in the
same conditions and related to segmentation error (objective 4, RQ2). Augmentation
and pretraining were then compared under cross-crop shift (objective 5, RQ3),
and uncertainty was evaluated as a referral signal (objective 6, RQ4). The first five objectives are
met. The sixth is met only in part: the signal is real but moderate, and it is
uneven across crops.

## 6.3 Contribution to Knowledge

1. A documented, duplicate-cleaned and support-filtered PlantSeg corpus with frozen
   splits, so the comparison can be reproduced rather than reassembled.
2. A controlled comparison of four architectures under one fixed training recipe,
   in-domain and under crop and disease shift.
3. The finding that cross-crop deployment preserves localisation but breaks the
   severity proxy, with a formal baseline showing that four crops fall below a
   trivial predictor.
4. A pixel-level decomposition showing that severity bias is exactly
   false-positive minus false-negative area, and that the failure is one of
   precision rather than calibration.
5. Controls that separate intrinsic crop difficulty from unseen-crop difficulty,
   plus an augmentation ablation and a pretrained-versus-scratch control.
6. An evaluation of uncertainty-based referral for this failure mode, including
   its uneven performance across crops.

## 6.4 Future Recommendations

- **Calibration and mitigation.** Test whether severity can be recovered by
  recalibrating per crop, or by predicting severity from features explicitly
  conditioned on the crop's appearance.
- **Leaf-relative severity.** Move from an image-relative proxy to a
  leaf-area-normalised severity, which is closer to the agronomic quantity and
  would require leaf segmentation as an intermediate step.
- **Domain adaptation.** Given that the unseen crop's appearance is the main
  driver, test unsupervised or few-shot adaptation using a handful of images from
  the target crop.
- **Deployment triage.** Combine the uncertainty score with a crop detector so
  that the referral rule can be evaluated on images whose crop is not known in
  advance.

Two recommendations follow. A severity model should be validated on the crop it
will be used on, because a cross-crop average is not a deployment guarantee. A
deployment should also report severity in bands rather than as a precise number,
because the error at high severity can change a treatment decision. Both rest on
the same finding: the mask transfers better than the severity value, and the
severity value is what a grower needs.
