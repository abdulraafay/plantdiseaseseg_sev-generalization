# Chapter 5 — Results and Discussions

This chapter reports the results and discusses their meaning. Sections 5.2–5.17
present the measurements: in-domain performance, cross-crop generalisation, the
per-crop analysis, the mechanism, the controls, the disease-shift results and the
agreement analysis. Sections 5.18–5.23 discuss those results, and Section 5.24
summarises the chapter.

## 5.1 Introduction

The results are presented in the order of the research questions. RQ1 and RQ2 are
answered together: localisation and severity are each measured in-domain, then
under crop and disease shift, so that the two answers can be compared directly.
The augmentation and pretraining experiments answer RQ3, and the uncertainty
analysis answers RQ4. Headline estimates carry bootstrap intervals, and the chapter
distinguishes throughout between the class-agnostic localisation metrics and the
image-relative severity proxy.

## 5.2 Localisation

All four architectures localised disease well. Foreground Dice, the overlap
between predicted and true diseased tissue with all disease classes pooled, ranged
from 0.74 to 0.81. Mean IoU ranged from 0.31 to 0.49. For localisation the ranking
was monotone in capacity: U-Net was weakest, followed by DeepLabV3+, then
SegFormer, and ConvNeXt-B was strongest. A trivial predictor that labelled every
pixel diseased reached only foreground Dice 0.36, so the overlap reflected genuine
detection not class imbalance.

## 5.3 Severity proxy

The same models estimated the severity proxy with R² between 0.65 and 0.78 and MAE
between 0.055 and 0.076. Severity did not follow the same order as localisation.
U-Net's R² (0.662) was slightly above DeepLabV3+'s (0.648) with equal MAE (0.076),
so only SegFormer and ConvNeXt-B separated clearly from the two smaller models.

## 5.4 In-domain results

Table 5.1 reports the pooled in-domain scores for the four architectures.

Table 5.1 — In-domain performance of the four architectures (pooled test set).
| model | foreground Dice | mIoU | MAE | R² |
|---|---|---|---|---|
| U-Net / ResNet-34 | 0.738 | 0.314 | 0.076 | 0.662 |
| DeepLabV3+ / ResNet-50 | 0.771 | 0.405 | 0.076 | 0.648 |
| SegFormer / MiT-B2 | 0.808 | 0.470 | 0.066 | 0.706 |
| ConvNeXt-B | 0.813 | 0.492 | 0.055 | 0.784 |

![Figure 5.1 — In-domain performance of the four architectures.](../figures/fig02_in_domain.png)

On known crops the models found the disease and produced a severity proxy that
tracked the truth, but the result was not a solved problem. Mean IoU remained
between 0.31 and 0.49, and even the best severity agreement (CCC 0.83, Section
5.17) was below the 0.90 threshold used here for excellent agreement. The in-domain
result is the reference point for the cross-crop results. Any later failure is a
failure of generalisation, not an inability to fit the task.

## 5.5 Rank stability across architectures

The four architectures agreed on the average and on which classes were hard. Ranking the 58 disease classes by per-class Dice and correlating the
rankings pairwise gave a Spearman ρ between **+0.82 and +0.91**, with every 95 %
bootstrap interval above +0.70. The ordering of difficulty was a property of the data and the disease, not of the network: a class that was hard
for one architecture was hard for all of them.

![Figure 5.2 — Per-class difficulty is architecture-invariant: pairwise rank correlation of per-class Dice across the four in-domain models.](../figures/rq1_rank_heatmap.png)

*The remainder of the chapter reports the shift results for RQ1 and RQ2. Severity
is the image-relative disease-pixel-proportion proxy throughout. The baseline predicts the held-out
crop's mean severity. Because the baseline has R² = 0, a negative R² means the model performed worse than guessing that crop's average.*

## 5.6 The headline: localisation survives, severity does not

Holding out a whole crop degraded disease localisation modestly, but degraded the
severity proxy severely. The like-for-like comparison uses the 14 crops that have
both an in-domain oracle score and a crop-holdout score. On those crops, foreground
Dice fell from **0.755** to **0.656** and severity R² from **+0.484** to
**+0.163**: paired drops of **0.098** and **0.321** (Section 5.16). The pooled
in-domain figures in Table 5.1 (Dice 0.783, R² 0.700) are a different comparator:
they average four models over the full test set, not the same 14 crops. The paired
row is the one used in the abstract and conclusion.

Localisation is reported with class-agnostic foreground metrics. Class-aware mean
IoU is reported in-domain only, because a closed-set head scores zero on the
held-out class and would pull the mean down mechanically (Section 3.7).

Table 5.2 — Cross-crop performance by experiment and backbone (mean ± SD across folds).
| experiment | crops | foreground Dice | foreground IoU | MAE | R² | folds with R² < 0 |
|---|---|---|---|---|---|---|
| E5 — DeepLabV3+, A2 | 14 | 0.656 ± 0.057 | 0.491 ± 0.063 | 0.102 | +0.163 ± 0.313 | 4 |
| E6 — ConvNeXt-B, A2 | 9 | 0.714 ± 0.064 | 0.560 ± 0.080 | 0.085 | +0.347 ± 0.237 | 0 |

E5 and E6 cover different crop sets (14 and 9), so their means are not directly
comparable. Table 5.4 gives the like-for-like comparison on the nine shared crops,
and Table 5.6 compares the augmentation rungs separately.

![Figure 5.3 — In-domain versus cross-crop performance.](../figures/fig03_in_domain_vs_loco.png)

The two behaviours differed in kind as well as in size. Localisation lost a few
points of overlap and remained usable for large lesions, but was weakest for small
ones: band means were 0.31–0.45 on near-zero and low-severity images against
0.68–0.71 on high-severity images (Section 5.18). The severity proxy stopped
tracking the truth: a mean R² of +0.163 is close to useless, and its spread
(±0.313) was larger than its mean. Section 5.17 shows that the model was globally
unbiased and correctly scaled but imprecise, with the imprecision taking the form
of compression toward the mean.

## 5.7 Formal baseline comparison

The crop-mean baseline made the claim that some crops fell below a trivial
predictor precise. **Four of the fourteen crops were worse than predicting the
crop's mean severity**: Garlic (R² −0.412), Zucchini (−0.349), Wheat (−0.147) and
Grape (−0.009). On these crops the severity estimate was noisy and, worse, it
carried less information than the crop's own average.

## 5.8 Per-crop analysis

The full per-crop breakdown for the primary backbone, ordered by severity R², is
given in Table 5.3.

Table 5.3 — Per-crop severity breakdown for the primary backbone, ordered by R². fg Dice and fg IoU are foreground Dice and IoU: the overlap with diseased tissue, with all disease classes pooled.
| held-out crop | n | fg Dice | fg IoU | MAE | R² | bias | mean GT | mean pred | vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| Garlic | 158 | 0.604 | 0.433 | 0.073 | −0.412 | +0.025 | 0.107 | 0.132 | worse |
| Zucchini | 264 | 0.660 | 0.492 | 0.202 | −0.349 | +0.056 | 0.333 | 0.389 | worse |
| Wheat | 1080 | 0.549 | 0.378 | 0.115 | −0.147 | −0.064 | 0.185 | 0.122 | worse |
| Grape | 391 | 0.608 | 0.437 | 0.122 | −0.009 | −0.072 | 0.230 | 0.158 | worse |
| Potato | 136 | 0.699 | 0.538 | 0.053 | +0.046 | +0.020 | 0.114 | 0.134 | better |
| Soybean | 469 | 0.721 | 0.564 | 0.154 | +0.140 | −0.132 | 0.382 | 0.249 | better |
| Tomato | 644 | 0.625 | 0.455 | 0.090 | +0.157 | −0.005 | 0.175 | 0.170 | better |
| Citrus | 414 | 0.581 | 0.409 | 0.052 | +0.165 | −0.015 | 0.095 | 0.080 | better |
| Cucumber | 372 | 0.731 | 0.576 | 0.146 | +0.296 | +0.033 | 0.341 | 0.374 | better |
| Peach | 279 | 0.673 | 0.507 | 0.081 | +0.354 | −0.066 | 0.193 | 0.127 | better |
| Apple | 399 | 0.673 | 0.507 | 0.067 | +0.356 | +0.004 | 0.137 | 0.140 | better |
| Banana | 339 | 0.622 | 0.452 | 0.130 | +0.370 | −0.103 | 0.273 | 0.170 | better |
| Corn | 419 | 0.733 | 0.579 | 0.090 | +0.568 | −0.025 | 0.256 | 0.231 | better |
| Coffee | 188 | 0.709 | 0.549 | 0.049 | +0.744 | −0.031 | 0.136 | 0.106 | better |

The table counts every surviving image of each held-out crop: 5,552 in total.
Of these, 5,213 belong to the 58-class eligible corpus. The remaining 339 are
from diseases below the 50-image support floor and appear only at test time. This
was deliberate: the held-out crop is evaluated as it exists in the data, not only
on the classes used for training. The held-out test sets are therefore slightly
stricter than the training corpus.

![Figure 5.4 — Severity R² per held-out crop.](../figures/cross_crop_r2_by_crop.png)

## 5.9 Qualitative examples

The numbers above show that the severity proxy degraded. The panels in Figure 5.5
show what that looked like. The five examples were drawn from the ConvNeXt-B arm,
which covered the crops whose severity R² went negative on the primary backbone.
Because it was the strongest arm, it showed the milder version of the failure.

![Figure 5.5 — Qualitative examples: input, ground truth and prediction for a good case, a moderate failure, a severe failure, a case where severity works, and a case where it is unreliable.](../figures/qualitative_panel.png)

- **Good case (Corn, foreground Dice 0.995).** A large, well-defined lesion was
  found almost exactly, and the severity proxy was 0.902 against a true 0.897.
- **Moderate failure (Grape, Dice 0.390).** The model found only part of the
  diseased region and under-reported severity (0.067 against 0.118).
- **Severe failure (Zucchini, Dice 0.223).** The model over-segmented badly,
  labelling 0.932 of the image as diseased against a true 0.117, an over-report of
  nearly eight-fold.
- **Severity works (Tomato, Dice 0.986).** On a substantial lesion the model was
  near-exact (0.615 against 0.604).
- **Severity unreliable (Wheat, Dice 0.454).** The model missed diseased tissue
  and under-reported severity (0.084 against 0.285).

These are individual illustrations; the tables report the average case. A second
Zucchini image (`zucchini_powdery_mildew_Bing_0298.jpg`, where `Bing` records the
image source and `0298` is the index) shows the more typical high-severity
failure: foreground Dice 0.917, but severity 0.729 → 0.859, an error of 13
percentage points. The mask was close; the scalar was not (Figure 5.6).

![Figure 5.6 — A second Zucchini case (zucchini_powdery_mildew_Bing_0298.jpg): input, ground truth and prediction. Foreground Dice is 0.917, but severity is 0.729 → 0.859.](../figures/qualitative_bing_0298.png)

The two failure modes were visible directly: over-segmentation went together with
over-reporting (Zucchini), and under-segmentation with under-reporting (Wheat).
The panels show the association discussed in Section 5.12.

## 5.10 What distinguishes the failing crops

The four failing crops did not share a single obvious visual property, and the failure was not explained by low severity alone. Among the four, Garlic had the lowest mean severity (0.107), but Citrus had an even lower mean (0.095) and succeeded. Each crop failed for a different reason.

- **Garlic** had the worst R² (−0.412). Its Dice (0.604) was low but not the
  lowest, so poor detection alone did not explain the failure.
  Precision was the lowest of the four (0.547), the model habitually marked
  healthy tissue as diseased, and the resulting severity estimates carried no
  ranking information.
- **Wheat** had the largest test set (1,080 images) and a low foreground recall
  (0.455). The model missed diseased tissue and under-reported severity
  (bias −0.064).
- **Zucchini** had the highest MAE (0.202) and a small positive bias (+0.056 on a
  mean of 0.333). Its Dice (0.660) was mid-range, so the error was not purely
  localisation: individual estimates were scattered around the truth rather than
  shifted in one direction.
- **Grape** was a borderline case (R² −0.009) with a negative bias (−0.072) and
  moderate Dice (0.608).

So the failing crops were heterogeneous. The common thread was not visual. The model's error on these crops was unstructured: it did not take the form of a uniform scaling of severity.

## 5.11 Is the behaviour consistent across models?

Repeating the protocol with the stronger ConvNeXt-B backbone on nine crops made
the effect substantially smaller.

Table 5.4 — Per-crop severity R²: DeepLabV3+ versus ConvNeXt-B.
| crop | DeepLabV3+ R² (E5) | ConvNeXt-B R² (E6) |
|---|---|---|
| Garlic | −0.412 | +0.228 |
| Zucchini | −0.349 | +0.002 |
| Wheat | −0.147 | +0.072 |
| Grape | −0.009 | +0.114 |
| Potato | +0.046 | +0.457 |
| Soybean | +0.140 | +0.534 |
| Tomato | +0.157 | +0.538 |
| Apple | +0.356 | +0.441 |
| Corn | +0.568 | +0.734 |

ConvNeXt-B **removed all four negative-R² cases** and lifted every crop. The
direction of the cross-crop effect was consistent across architectures,
since severity generalised worse than localisation on both, but its magnitude was
architecture-dependent. A stronger backbone substantially mitigated the effect
without closing the gap entirely.

## 5.12 The mechanism behind the severity error

Severity is the predicted diseased-pixel fraction, and the truth is the same
fraction in the ground-truth mask. For an image with *N* pixels (*N* is the pixel
count of that image, not the number of images), let *FP* and *FN* be the numbers of
foreground false-positive and false-negative pixels after all disease classes are
pooled. Then

severity bias = predicted fraction − true fraction = (*FP* − *FN*) / *N*.

This is an identity. The observed Spearman correlation of **+0.962** between the
precision–recall imbalance and the bias, and the **72 of 72** sign agreement over
the 72 folds, therefore confirm the arithmetic rather than supply independent
evidence of a mechanism. They are a useful check that no third factor dominates,
but the explanatory work has to be done by asking where the *FP* and *FN* pixels come
from.

Table 5.5 — Severity bias decomposed into false-positive and false-negative pixels by true-severity band (crop shift, ConvNeXt-B, 360 images).
| true severity | images | mean true severity | *FP*/*N* | *FN*/*N* | bias |
|---|---:|---:|---:|---:|---:|
| 0–0.05 | 83 | 0.027 | +0.048 | +0.009 | +0.038 |
| 0.05–0.15 | 113 | 0.097 | +0.045 | +0.029 | +0.017 |
| 0.15–0.30 | 79 | 0.222 | +0.064 | +0.062 | +0.002 |
| ≥0.30 | 85 | 0.469 | +0.049 | +0.173 | −0.124 |

The `images` column counts images in each band, not pixels. *FP*/*N* and *FN*/*N* are
per-image fractions averaged within the band, with *N* the pixel count of each
image. The sign changes with severity. In the lowest band, *FP*/*N* is five times
*FN*/*N*, so the model over-reports. In the highest band, *FN*/*N* is more than three
times *FP*/*N*, so it under-reports. This is the compression toward the mean reported
in Section 5.18, expressed in pixels.

The same decomposition by crop shows two failure modes. Zucchini (+0.130 FP/N)
and Cucumber (+0.123 in the disease-shift arm) over-report because they mark
healthy tissue as diseased. Soybean, Grape and Wheat under-report because they miss
lesions (FN/N 0.13–0.17). A single global correction cannot fix both signs, which is
why the error is not a constant offset.

![Figure 5.7 — Predicted versus actual severity proxy, pooled over the held-out crops.](../figures/cross_crop_severity_scatter.png)

![Figure 5.8 — Precision/recall imbalance versus severity bias.](../figures/fig05_precision_recall_bias.png)

![Figure 5.9 — The mechanism in pictures: over-segmentation over-reports (Zucchini, severity 0.05 → 0.97); under-segmentation under-reports (Soybean, 0.85 → 0.05).](../figures/qualitative_mechanism_panel.png)

## 5.13 Augmentation

The three augmentation rungs were compared on the same six held-out crops.

Table 5.6 — Augmentation ablation on the six held-out crops.
| rung | foreground Dice | foreground IoU | MAE | severity R² |
|---|---|---|---|---|
| A0 (none) | 0.703 | 0.544 | 0.086 | +0.346 |
| A1 (geometric only) | 0.685 | 0.523 | 0.093 | +0.273 |
| A2 (geometric + photometric) | 0.677 | 0.513 | 0.096 | +0.210 |

The aggregate ordering was monotone: A0 was better than A1, and A1 better than A2,
on every metric. Crop by crop it was not universal. Apple reversed the order, and
on Corn the A1 rung was marginally the best. No crop gained clearly from the extra
augmentation, and A2 was the weakest rung on Dice in five of the six. Adding
augmentation hurt both localisation and severity under cross-crop shift, and the
same ordering held in-domain (E2a A0 0.800 > E2b A1 0.777 > E2 A2 0.771).

Three qualifications bound this result. It rests on a single seed per rung and
Table 5.6 reports point estimates with no interval or test. The schedule was fixed
at 20,000 iterations, so the heavily augmented A2 arm may be under-trained rather
than intrinsically worse; the compute-matched caveat applies here as it does to
the from-scratch arm. Because every headline experiment uses A2, the cross-crop
comparison is internally consistent but its absolute scores are not the best the
architecture could reach. The ablation is therefore a screen against one obvious
mitigation, not a general claim about augmentation.

## 5.14 Controls

Two controls separated a hard crop from an unseen crop.

Table 5.7 — Oracle control (E7): the in-domain checkpoint re-scored on each held-out crop's test images, so the crop was seen during training.
| crop | images | foreground Dice | MAE | R² |
|---|---:|---:|---:|---:|
| Apple | 82 | 0.768 | 0.044 | +0.783 |
| Banana | 71 | 0.799 | 0.093 | +0.773 |
| Citrus | 82 | 0.690 | 0.044 | +0.446 |
| Coffee | 35 | 0.803 | 0.046 | +0.863 |
| Corn | 84 | 0.804 | 0.068 | +0.699 |
| Cucumber | 76 | 0.738 | 0.134 | +0.299 |
| Garlic | 31 | 0.681 | 0.058 | +0.136 |
| Grape | 74 | 0.704 | 0.110 | −0.118 |
| Peach | 59 | 0.831 | 0.045 | +0.781 |
| Potato | 27 | 0.770 | 0.034 | +0.817 |
| Soybean | 91 | 0.842 | 0.091 | +0.746 |
| Tomato | 125 | 0.700 | 0.081 | +0.412 |
| Wheat | 192 | 0.736 | 0.076 | +0.379 |
| Zucchini | 52 | 0.699 | 0.172 | −0.242 |

- **Oracle.** Zucchini and Grape had negative R² even when the crop was seen, so
  they were intrinsically hard. Garlic and Wheat were positive in-domain but
  failed under shift, so their difficulty was attributable to the unseen crop
  rather than to the crop itself.
- **Leave-disease-out.** Holding out a single disease while keeping its crop was
  no milder once the comparison was made like-for-like (Section 5.16). The
  within-disease means were −0.012 and −0.064, so neither shift preserved the
  ranking of images by severity.

## 5.15 Pretrained versus from-scratch

The transfer rung asked whether the pretrained representation carried the result.
A model trained from random initialisation under the identical, compute-matched
schedule performed far worse on both axes, in-domain and cross-crop alike.

Table 5.8 — Pretrained versus from-scratch, in-domain and cross-crop.
| setting | arm | foreground Dice | foreground IoU | MAE | R² |
|---|---|---|---|---|---|
| in-domain | ImageNet (T1) | 0.771 | 0.627 | 0.076 | +0.648 |
| in-domain | from scratch (T0) | 0.607 | 0.436 | 0.176 | −0.508 |
| cross-crop (6 folds) | ImageNet (T1) | 0.677 | 0.513 | 0.096 | +0.210 |
| cross-crop (6 folds) | from scratch (T0) | 0.532 | 0.369 | 0.177 | −1.610 |

Cross-crop, the from-scratch model was worse than the crop-mean baseline on **all
six** folds (R² −1.610), and even in-domain its severity R² was negative. ImageNet
pretraining was not a marginal convenience here: it was what made the severity
proxy usable at all.

**Caveat.** Both arms ran the same 20,000-iteration schedule, the compute-matched
design used throughout the thesis. A from-scratch model would need more
iterations to converge, and its training loss stayed far above the pretrained
arm's, so this comparison conflates no pretraining with not yet converged. The
defensible claim is that under a compute-matched schedule, from-scratch training
did not reach the pretrained model's performance, not that pretraining is
necessary in principle.

## 5.16 Disease shift: holding out a disease instead of a crop

The crop-holdout protocol changes two things at once: the model loses the crop's
appearance and its diseases. The leave-disease-out sweep (E8) separated them by
holding out one disease at a time while keeping its crop in training. All 58
diseases were covered. Nine crops have only one disease, so holding out that
disease also removes the crop from training. Those nine folds (Bean, Bell pepper,
Cabbage, Cherry, Ginger, Lettuce, Maple, Rice and Squash) are therefore
crop-and-disease holdouts rather than clean disease-shift folds and were excluded,
leaving **49 clean folds**.

Table 5.9 — The shift ladder: in-domain, crop shift and disease shift.
| condition | folds | foreground Dice (95 % CI) | severity R² (95 % CI) | folds with R² < 0 |
|---|---|---|---|---|
| in-domain (pooled) | 4 | 0.783 [0.754, 0.811] | +0.700 [+0.655, +0.754] | 0 |
| in-domain (paired, 14 crops) | 14 | 0.755 [0.728, 0.783] | +0.484 [+0.306, +0.654] | 0 |
| crop shift (E5) | 14 | 0.656 [0.627, 0.686] | +0.163 [+0.003, +0.318] | 4 |
| disease shift (E8) | 49 | 0.636 [0.593, 0.674] | −0.012 [−0.277, +0.193] | 17 |

The pooled in-domain row averages the four models over the full test set. The
paired row averages the same 14 crops as the crop-shift row, so only the paired
row is a like-for-like comparison. The abstract and conclusion report the paired
difference.

![Figure 5.10 — The shift ladder: in-domain, crop shift and disease shift, with 95 % bootstrap confidence intervals.](../figures/rq3_shift_ladder.png)

Localisation was equally robust to both shifts. Foreground Dice was 0.656
[0.627, 0.686] under crop shift and 0.636 [0.593, 0.674] under disease shift. The
intervals overlap, so the difference is not meaningful. Holding out a disease was
no easier than a whole crop.

Like-for-like, the two shifts were equally damaging to severity. The crop-shift R²
of +0.163 was computed over a test set that spans several diseases, so part of it
reflected the model telling diseases apart. Recomputed within a single disease,
crop shift gave a mean R² of **−0.064** and disease shift **−0.012** (medians +0.14
and +0.23 respectively, so the crop-shift mean was dragged down by a long tail).
Neither shift was milder: **both removed the model's ability to rank severity
within a disease**.

The paired drop was significant. On the 14 crops that had both an in-domain oracle
and a crop-holdout score, the paired drop was Δ foreground Dice **−0.098**
(Wilcoxon p = 0.0010) and Δ R² **−0.321** (p = 0.0019). Both intervals excluded
zero. These two tests form one confirmatory family; Benjamini–Hochberg adjustment
over m = 2 gives q = 0.0020 for Dice and q = 0.0019 for R², so both remain
significant. The other p-values in this chapter are descriptive and are not part
of that family.

A nested sum of squares over the signed error attributed **7 %** of its variance
to the crop, **18 %** to the disease within a crop, and **75 %** to the individual
image. The failure was predominantly image-level rather than a property of whole
crops or diseases.

Thin data did not explain it. Across the 49 clean folds, the number of test images
in a held-out disease was essentially unrelated to performance: the Spearman rank
correlation was +0.009 for Dice (p = 0.95) and +0.052 for R² (p = 0.72). A
correlation this close to zero means there is no evidence that folds with fewer
images performed worse, so the failures were not an artefact of small test sets.
These p-values are descriptive and lie outside the Benjamini–Hochberg family used
for the paired tests.

![Figure 5.11 — Severity R² for every held-out disease, sorted, with red bars below the disease-mean baseline. The two panels are scaled independently.](../figures/ldo_r2_by_disease.png)

![Figure 5.12 — Disease shift: best, median and worst foreground Dice on an unseen disease (E8).](../figures/qualitative_disease_panel.png)

The failure was not uniform: many diseases were fine, while a long tail (Wheat
head scab, Maple tar spot) fell far below the baseline.

## 5.17 Severity agreement: Lin's concordance correlation

R² is a variance-explained ratio, so it is sensitive to how tightly the held-out
severities are spread (Section 5.16). A low or negative R² can mean a mis-scaled
model, a biased model, or a test set whose severities are all similar, a
range-dependence documented in phytopathometry (Chiang and Bock 2021). The
severity proxy was therefore also scored with **Lin's concordance correlation
coefficient (CCC)** (Lin 1989), which factorises as Equation 5.1:

CCC = precision (Pearson *r*) x bias coefficient                 (5.1)

bias coefficient = 2 / (*v* + 1/*v* + *u*^2)                        (5.2)

where the *scale shift* `v` in Equation 5.2 is the ratio of the two standard deviations (1 =
perfect). The *location shift* `u` is the normalised difference of the two means
(0 = perfect). CCC = 1 is perfect agreement, and a constant predictor gives
CCC = 0. Bock et al. (2020) report that CCC values above about 0.90 are often
treated as excellent agreement in measurement science, while noting that other
criteria are more conservative; that threshold is used here.

Table 5.10 — Severity agreement (Lin's CCC) and its components per condition.
| condition | CCC (95 % CI) | precision *r* | scale shift | location shift | bias coef |
|---|---|---|---|---|---|
| in-domain (DeepLabV3+/R50) | 0.831 [0.796, 0.862] | 0.837 | 0.97 | −0.12 | 0.992 |
| crop shift (E5, DeepLabV3+/R50) | 0.633 [0.514, 0.723] | 0.643 | 1.05 | +0.18 | 0.983 |
| crop shift (E6, ConvNeXt-B) | 0.687 [0.526, 0.804] | 0.704 | 1.12 | +0.19 | 0.976 |
| disease shift (E8, 49 clean) | 0.653 [0.523, 0.748] | 0.662 | 1.04 | +0.16 | 0.987 |

Intervals are 95 % bootstrap CIs: over folds for the shift conditions, and over
images for the single in-domain run.

![Figure 5.13 — Severity agreement: actual versus estimated severity proxy per condition, with the line of perfect agreement.](../figures/agreement_ccc.png)

- **The loss was precision, not calibration.** The scale shift stayed within
  0.97–1.12 of unity and the bias coefficient within 0.976–0.992 of one, so the
  model was neither mis-scaled nor offset: its predicted severity had
  approximately the right spread and the right average. Agreement fell because
  precision `r` fell, from 0.84 in-domain to 0.64–0.70 under shift. The model
  disagreed with the truth about individual images.
- **Even in-domain, agreement was below the human-rater bar.** In-domain CCC was
  0.83, under the ≈0.90 that phytopathology treats as excellent agreement. The shift conditions (0.63–0.69) fell well below it.
- **CCC and R² agreed on the direction, but CCC remained interpretable.** Both
  fell sharply under shift, yet CCC never turned negative, because it does not
  divide by the test set's severity variance.

Calibration was checked directly. Expected calibration error was 0.038 in-domain,
0.069 under crop shift and 0.062 under disease shift; the Brier score was 0.016,
0.031 and 0.029. Both increased under shift, consistent with the fall in precision.
Bland–Altman limits of agreement were −0.234 to +0.281 in-domain, −0.324 to +0.294
under crop shift and −0.352 to +0.294 under disease shift, with mean differences of
+0.024, −0.015 and −0.029. The width of those limits is the individual-image
imprecision that CCC summarises.

The pattern is consistent with Section 5.12. The model was not systematically biased: it misplaced disease pixels, and the severity error followed.

## 5.18 Localisation and severity generalise differently

Cross-crop deployment produced two different failures. On average, localisation
degraded modestly: the model still found diseased tissue on a crop it had never
seen, at foreground Dice around 0.66–0.71 against 0.77–0.81 in-domain. That
average hides a severity gradient. When the test images are split by their true severity, Dice is 0.31–0.43 on near-zero images and 0.68–0.71 on high-severity images. The high-versus-low difference is +0.23 in the disease shift and +0.22 in the cross-crop arm (Table 5.11). The model is weakest where the
lesion is small.

The severity proxy failed in a different way. Its R² fell from 0.48 to 0.16, and
the loss was precision rather than a constant offset (Section 5.17). The marginal
spread was close to right (scale shift 0.97–1.12), but low precision produced a
regression slope of 0.59–0.68: predictions were compressed toward the mean. Low
severities were over-predicted and high severities under-predicted.

Table 5.11 — Severity-stratified performance on the full corpus (E8, 5,868 images).
| band | n | GT mean | Pred mean | bias | MAE | Dice | Dice < 0.5 | \|error\| ≥ 0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| near-zero (<1%) | 184 | 0.006 | 0.043 | +0.037 | 0.038 | 0.307 | 74.5% | 16.8% |
| low (1–5%) | 1,015 | 0.031 | 0.063 | +0.032 | 0.045 | 0.448 | 55.4% | 17.7% |
| mild (5–20%) | 2,358 | 0.112 | 0.111 | −0.001 | 0.069 | 0.529 | 41.1% | 46.5% |
| high (>20%) | 2,311 | 0.430 | 0.340 | −0.090 | 0.158 | 0.680 | 21.7% | 72.4% |

Bands are ground-truth severity, bias is predicted minus true, and Dice is
foreground Dice. This descriptive table uses all E8 test images, including nine
crop-and-disease folds; Table 5.9 gives the clean 49-fold aggregate. The corpus
contains no zero-severity images (minimum 0.0001), so near-zero is the lowest
band. The cross-crop arm (E6, 360 images) shows the same ordering:
Dice 0.43, 0.49, 0.65 and 0.71, with bias +0.019, +0.042, +0.006 and −0.067. The
high-versus-low differences were +0.22 Dice and −0.11 bias there, and +0.23 Dice
and −0.12 bias on the full corpus. High-severity Dice was higher in all eight E6
folds and in 40 of the 43 E8 folds with at least five images in both bands. The
tests resample whole folds, not images.

This is consistent with the plant-disease literature. Mohanty et al. (2016) and
Singh et al. (2020) show that classification accuracy falls when the capture
condition changes; the quantity read from a mask falls too. Bock et al. (2020)
show that severity is difficult to measure even for humans, and a segmentation
model inherits that difficulty.

The practical implication is that a mask-only report would overstate readiness. A
user who sees an accurate outline may assume that the number beside it is equally
accurate. A deployment should report the two outputs with separate uncertainty
statements, or withhold severity when the crop is outside the validated set.

## 5.19 Why severity fails

Two candidate explanations can be ruled out. Neither a constant offset nor a
mis-scaled range explains the error: the CCC decomposition put the scale shift at
0.97–1.12 and the bias coefficient at 0.98–0.99 under every shift, while precision
fell from 0.84 to 0.64–0.70 (Section 5.17). The stratified table shows the same
loss: extreme severities are pulled toward the middle, with a regression slope of
0.68 on the full corpus and 0.59 in the cross-crop arm (Table 5.11). A calibration
step could correct the average level but would not recover the lost ranking of
individual images.

The pattern also held for an unseen disease: within a single disease the severity
R² was **−0.012** under disease shift and **−0.064** under crop shift, so neither
shift preserved the ordering of images by severity. Label noise, class imbalance
and image composition could each produce part of this pattern; the cleaner corpus,
the per-crop analysis and the framing checks weaken, but do not eliminate, those
alternatives. The decomposition in Section 5.12 locates the error in
false-positive versus false-negative pixels; why the model misses lesions on some
crops and hallucinates them on others remains open.

## 5.20 The role of capacity

The stronger ConvNeXt-B backbone left the direction of the effect unchanged while
reducing its size: it lifted every held-out crop and removed all four negative-R²
cases. Capacity bought robustness but did not close the gap, so it is a risk
reduction rather than a guarantee when the deployment crop is unknown.

## 5.21 What the augmentation result means for the headline

Because every headline run uses A2, the cross-crop comparison is internally
consistent, but the absolute scores are not the best the architecture could reach.
A0 was 0.800 in-domain against 0.771 for A2, and 0.703 against 0.677 under crop
shift on the six shared crops. The direction of the cross-crop drop is therefore
unlikely to be an artefact of the rung, but its size may be. The ablation used one
seed and no interval, so it is a screen rather than a definitive test.

## 5.22 Can the model flag its own failures? (RQ4)

Because the failure was not uniform, a model that could flag an individual image
as uncertain would be useful. The uncertainty analysis gave a moderate but
positive answer.

Table 5.12 — Uncertainty-based referral: AUROC by score and arm.
| arm | AUROC (entropy) | AUROC (MSP) | AUROC (variance) | Spearman(entropy, \|severity error\|) |
|---|---|---|---|---|
| ConvNeXt-B (9 folds) | 0.664 [0.600, 0.723] | 0.635 [0.569, 0.697] | 0.622 [0.563, 0.681] | 0.338 |
| DeepLabV3+ A0 (6 folds) | 0.697 [0.633, 0.747] | 0.664 [0.591, 0.718] | 0.615 [0.544, 0.669] | 0.372 |
| DeepLabV3+ (single pass, 6 folds) | 0.696 | 0.666 | — | 0.369 |

Intervals are 95 % bootstrap CIs over folds. Every entropy and MSP interval lies
above the 0.5 chance line, so the signal was statistically real, though moderate.

1. **The signal was real but moderate.** Predictive entropy detected the unseen
   crop at AUROC ≈ 0.66–0.70, and its correlation with the magnitude of the
   severity error was ≈ 0.34–0.37. It was far from a perfect detector.
2. **A single pass was as good as MC-dropout.** On DeepLabV3+, which has one
   dropout layer, the ten-pass MC estimate and the single-pass entropy agreed to
   within 0.001. Even on ConvNeXt, with many dropout layers, MC-dropout did not
   beat the plain score. The expensive procedure was not worth its cost here.
3. **Referral concentrated on the shifted crop.** At a 5 % review budget, 69 % of
   referred images belonged to the unseen crop under DeepLabV3+ A0, against an
   out-of-domain base rate of about 40 % in the combined pool (1.7× enrichment).
   This is precision for detecting crop shift, not precision for detecting the
   largest severity errors; the two targets are different.
4. **Risk–coverage showed a real but partial triage benefit.** Retained-image MAE
   is the mean absolute severity error on the images that are *not* referred to a
   human reviewer, so lower is better. For ConvNeXt-B, a 50 % review budget reduced
   it from 0.085 to 0.066, a 23 % reduction. For DeepLabV3+ A0 the reduction was
   32 % (0.087 to 0.059). Random referral would leave MAE at the baseline
   (0.085–0.087). An oracle that removed the largest errors would reduce it by
   about 75–78 % at the same budget. Entropy therefore captures part of the
   ranking, not most of it.

Table 5.13 — Risk–coverage: severity MAE of retained images as the most uncertain fraction is referred.
| referred | ConvNeXt-B | DeepLabV3+ A0 | random | oracle (ConvNeXt-B) |
|---:|---:|---:|---:|---:|
| 0 % | 0.085 | 0.087 | 0.085 | 0.085 |
| 10 % | 0.079 | 0.079 | 0.085 | 0.055 |
| 20 % | 0.076 | 0.075 | 0.085 | 0.042 |
| 30 % | 0.073 | 0.071 | 0.085 | 0.034 |
| 50 % | 0.066 | 0.059 | 0.085 | 0.021 |

Reductions are computed from unrounded fold means. For ConvNeXt-B the exact
values are 0.0851 and 0.0658, a 22.7% reduction reported as 23%; recomputing
from the rounded table values (0.085 and 0.066) gives 22%.

The signal was crop-dependent. Entropy detected Corn (AUROC 0.80), Grape (0.76)
and Tomato (0.73) well, but was near chance on Garlic (0.55) and Potato (0.50).
Uncertainty was a useful but uneven safeguard, which is why a single threshold is
not appropriate.

Table 5.14 — Per-crop AUROC for entropy under crop shift (em dash = crop not in that arm).
| crop | ConvNeXt-B | DeepLabV3+ A0 |
|---|---:|---:|
| Apple | 0.613 | 0.662 |
| Corn | 0.799 | 0.769 |
| Garlic | 0.545 | — |
| Grape | 0.757 | 0.742 |
| Potato | 0.497 | 0.552 |
| Soybean | 0.677 | 0.723 |
| Tomato | 0.728 | 0.736 |
| Wheat | 0.634 | — |
| Zucchini | 0.724 | — |

The operational reading is that a grower with limited review capacity can inspect
the most doubtful images first. Neither review budget replaces a calibrated
severity estimate, and the threshold should be set per crop rather than once for
the whole corpus.

## 5.23 Limitations

- **Severity is a proxy.** It measures the image-relative diseased-pixel
  proportion rather than leaf area. All severity claims carry that qualification.
- **R² is spread-sensitive.** R² divides by the test set's severity variance, so it
  is unstable when severities are similar and turns negative readily; for the
  disease shift the mean (−0.012) and median (+0.23) differ materially. CCC is
  reported alongside it (Section 5.17).
- **Leaf area is not annotated.** The masks label diseased tissue only, so the
  image-relative severity cannot be normalised by leaf area, and a framing
  confound cannot be excluded directly. Resolution and aspect, as weak proxies for
  framing, correlate with severity at |ρ| ≤ 0.10.
- **The baseline uses the held-out crop's mean**, which is an oracle quantity. It
  is the correct reference for asking whether the model beats a trivial predictor
  on this crop, but it cannot be deployed as a baseline.
- **Single seed.** The headline sweeps use one seed per configuration. Fold-to-fold
  spread is reported, and the severity error is decomposed into crop, disease and
  image components. Seed-to-seed variance is not estimated.
- **Strategy comparisons were run under crop shift only.** The augmentation and
  pretraining rungs were not repeated under disease shift.
- **The decomposition is arithmetic, not causal.** Severity bias is exactly
  false-positive minus false-negative pixels divided by image area. That identity
  locates the error but does not show why the pixels are misclassified; label
  noise and image composition remain possible contributors.
- **Referral precision has two meanings.** The 0.69 figure is precision for
  detecting the unseen crop, not precision for detecting the largest severity
  errors. The risk–coverage analysis is the direct test of the latter.
- **Disease shift covers 49 of 58 folds.** Nine crops have only one disease, so
  those folds are crop-and-disease holdouts and are excluded from the clean
  disease-shift estimate.
- **The scraped dataset** inherits any label noise that survived the duplicate and
  support filters.

## 5.24 Summary

Localisation survived both crop and disease shift on average, but was weakest on
small lesions: band means were 0.31–0.45 on near-zero
and low-severity images, against 0.68–0.71 on high-severity images. The severity
proxy did not survive. On the paired crops its R² fell from 0.48 to 0.16, four of
the fourteen held-out crops fell below the crop-mean baseline, and the loss was one
of precision rather than calibration. Predictions were compressed toward the mean,
with a regression slope of 0.59–0.68. The pattern held across architectures,
augmentation and pretraining. The bias decomposed exactly into false-positive
minus false-negative pixels, with false positives dominating at low severity and
false negatives at high severity. Uncertainty scores gave a moderate but real
referral signal.
