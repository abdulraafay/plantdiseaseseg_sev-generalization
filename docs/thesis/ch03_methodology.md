# Chapter 3 — Research Methodology

This chapter describes how the study was carried out. The corpus itself, the cleaning procedure and the exploratory analysis are reported in Chapter 4. What follows covers the research design, the four architectures, the common training
recipe, the factors under study, the evaluation protocols, the metrics and the
statistical treatment.

## 3.1 Introduction

The study is a controlled, quantitative comparison. Four segmentation
architectures are trained under one fixed recipe and then evaluated in-domain and
under two forms of distribution shift. Because the training budget, the loss, the
augmentation and the checkpoint rule are the same for every arm, a difference in
the results can be attributed to the model or to the shift rather than to a change
in setup. The five stages share one pipeline, and the factors under study are
changed one at a time. The approach is slower than tuning each architecture
separately, but it is the only way to attribute a difference to the model. The
cost is that no arm is at its individually optimal setting; the benefit is that
the comparison is fair.

## 3.2 Research design

The design is experimental and comparative, with a single training pipeline and a
fixed evaluation protocol. It has five stages:

1. **Corpus construction.** A scraped dataset is cleaned of near-duplicate images
   and filtered to diseases with enough support (Chapter 4).
2. **In-domain measurement.** Four architectures are trained on a fixed split of
   the cleaned corpus and scored on localisation and on the severity proxy.
3. **Shift measurement.** The same models are retrained with a whole crop held
   out, and separately with a single disease held out, and the two forms of shift
   are compared like-for-like. Stages 2 and 3 together answer RQ1 and RQ2.
4. **Strategy comparison.** Augmentation and pretraining rungs are compared under
   cross-crop shift (RQ3).
5. **Reliability measurement.** Predictive uncertainty is scored as a detector of
   unreliable predictions and as a referral rule (RQ4).

Each objective therefore has a corresponding method and result, and the mapping
from objectives to chapters is given in Section 1.3.

Table 3.1 lists the experiments behind the results in Chapter 5, with each
identifier traceable to its configuration in the run records.

Table 3.1 — Experiment register: the runs that produced the reported results.
| ID | Purpose | Model | Protocol and factors | Reported in |
|---|---|---|---|---|
| E1 | CNN baseline (RQ1–RQ2) | U-Net / R34 | In-domain, A2/T1 | Table 5.1 |
| E2 | Reference model (RQ1–RQ2) | DeepLabV3+ / R50 | In-domain, A2/T1 | Table 5.1 |
| E2a | No augmentation, in-domain (RQ3) | DeepLabV3+ / R50 | In-domain, A0/T1 | Section 5.13 |
| E2b | Geometric augmentation, in-domain (RQ3) | DeepLabV3+ / R50 | In-domain, A1/T1 | Section 5.13 |
| E3 | Transformer arm (RQ1–RQ2) | SegFormer / MiT-B2 | In-domain, A2/T1 | Table 5.1 |
| E4 | Strongest backbone (RQ1–RQ2) | ConvNeXt-B | In-domain, A2/T1 | Table 5.1 |
| E5 | Primary crop holdout (RQ1–RQ2) | DeepLabV3+ / R50 | LOCO 14 crops, A2/T1 | Tables 5.2–5.4 |
| E6 | Crop-holdout check (RQ1–RQ3) | ConvNeXt-B | LOCO 9 crops, A2/T1 | Tables 5.2, 5.4 |
| E7 | Oracle control | DeepLabV3+ / R50 | Re-scored in-domain checkpoint | Section 5.14 |
| E8 | Disease holdout (RQ1–RQ2) | DeepLabV3+ / R50 | LDO 58 folds (49 clean), A2/T1 | Tables 5.7–5.9 |
| E9 | No augmentation, cross-crop (RQ3) | DeepLabV3+ / R50 | LOCO 6 crops, A0/T1 | Table 5.6 |
| E9a | Geometric augmentation, cross-crop (RQ3) | DeepLabV3+ / R50 | LOCO 6 crops, A1/T1 | Table 5.6 |
| E10 | From-scratch control (RQ3) | DeepLabV3+ / R50 | In-domain and LOCO 6, A2/T0 | Table 5.8 |
| E12 | Uncertainty and referral (RQ4) | E5 checkpoints | Evaluation only | Table 5.12 |

The stages are ordered by dependency. The corpus must exist before it can be
split, and the split must be frozen before a model can be trained. The in-domain
result must exist before the shift result can be interpreted. The strategy
comparison must use the same folds as the shift result, and the uncertainty
analysis must use trained checkpoints. Reversing the order would either leak
information or compare conditions that are not matched. The sequence follows from
the design rather than from administrative convenience.

## 3.3 Architectures

Four architectures were compared under a common training recipe, so that any
difference between them could be attributed to the model.

Table 3.2 — The four architectures compared, with their backbones.
| Arm | Architecture | Backbone |
|---|---|---|
| U-Net | encoder–decoder CNN with skip connections | ResNet-34 |
| DeepLabV3+ | atrous spatial pyramid + decoder | ResNet-50 |
| SegFormer | hierarchical transformer, no positional encoding | MiT-B2 |
| ConvNeXt-B | modern convolutional backbone | ConvNeXt-Base |

The U-Net served as the cheap classical baseline. DeepLabV3+ was the reference
model for the large sweeps. SegFormer represents the transformer family.
ConvNeXt-B is included because it is the strongest family in the PlantSeg
benchmark and therefore guards against the conclusion being an artefact of a
single backbone. Where ConvNeXt used a different head, the head was kept identical
to the DeepLabV3+ arm so that the backbone was the variable under test.

The four arms also differ in cost: U-Net with ResNet-34 is cheapest,
DeepLabV3+ with ResNet-50 is the reference, SegFormer with MiT-B2 is more
expensive, and ConvNeXt-B is the most expensive. A ranking that ignores cost would
favour the largest model by construction, so the thesis reports the ranking and the
budget separately. ConvNeXt-B is a robustness check rather than a like-for-like
replacement: the question is whether the conclusion survives a stronger backbone,
not whether the strongest backbone wins.

## 3.4 Training recipe

- Input resolution was 512×512, with a batch size of 8 and automatic mixed
  precision.
- Every run used 20,000 iterations, so a comparison was never confounded by a
  longer schedule.
- The loss was a sum of cross-entropy and Dice (`ce_dice`), with class weights
  capped at a maximum ratio of 15 and a Dice weight of 0.5.
- The optimiser was AdamW with a learning rate of 6 × 10⁻⁵, weight decay 0.01,
  gradient clipping at 1.0, a linear warm-up over 1,500 iterations and polynomial
  decay (power 0.9) over the remaining 20,000.
- Checkpoint selection used a validation split drawn only from the training
  crops, so the held-out crop never influenced which checkpoint was kept.
- Every run used a fixed seed and wrote a resolved configuration, an environment
  lock file and a status record, so any number can be reproduced.

The recipe is deliberately plain. A 512×512 input keeps lesions visible while
fitting the available memory, and a batch size of 8 fits the target hardware. The
`ce_dice` loss is standard for imbalanced segmentation, and the class-weight cap
prevents a single rare disease from dominating. AdamW with a warm-up-then-polynomial
schedule was stable across the four architectures, which matters when the
architecture is the variable under test. A more elaborate recipe could improve one
arm, but it would weaken the comparison. Appendix C records the full environment
and every resolved setting.

## 3.5 Factors under study

**Augmentation rungs.** Three levels were compared:

- **A0**: no augmentation
- **A1**: geometric only (flips, rotation, scale)
- **A2**: geometric plus photometric (brightness, contrast, gamma, colour jitter,
  blur, noise).

**Transfer rungs.** ImageNet-initialised weights (T1) were compared with random
initialisation (T0) to test how much the pretrained representation contributed.

The factors are chosen to match the questions. Augmentation is the cheapest
mitigation a practitioner can apply, so the ladder asks whether more of it helps.
Pretraining is the most common source of transferred representation, so the
transfer rung asks how much of the result depends on it. The rungs are ordered
from none to stronger, which makes the comparison a trend rather than a pair of
unrelated settings. The same six folds are used for every rung, so the comparison
is paired. The in-domain rungs answer the complementary question: whether a factor
that helps under shift also helps without shift.

## 3.6 Cross-crop protocol (leave-one-crop-out)

For each crop in turn, the model was trained on the other crops and evaluated on the held-out crop. The protocol is abbreviated LOCO below. The held-out crop
contributed nothing to training or to checkpoint selection. That protocol is the operational definition of deployment on an unseen crop used throughout. It is stricter than a random split because it removes the crop's appearance as well as its specific images.

The primary sweep held out all **14 crops** that contain at least two diseases
with sufficient support, using DeepLabV3+ (E5). A robustness sweep repeated the
protocol with ConvNeXt-B on **nine of the 14 crops** (E6): the six that form the
standard subset, plus the three whose severity R² was negative on the primary
backbone. E6 was a robustness check rather than a replication of E5. It used fewer
crops because its purpose was to test whether the strongest backbone changed the
conclusion, not to re-measure the same 14 numbers.

Leakage is controlled at three points. The held-out crop is removed from training
and validation, so it cannot influence the weights or the checkpoint. The
validation split is drawn only from the training crops, so early stopping cannot
see the test crop. The test set is frozen before the run, so no decision after
training can change it. These controls are simple, but they are the difference
between a cross-crop result and a random-split result. The same logic applies to
the disease holdout: the held-out disease is removed from training while its crop
remains, so the model cannot memorise the disease's appearance.

## 3.7 Metrics

**Localisation.** Foreground Dice and foreground intersection over union (IoU)
measure how well the predicted diseased region overlaps the true region. All
disease classes are pooled into one positive class, so the measures are
class-agnostic and remain defined even when the model has never seen the class it
is asked to segment. They are the headline localisation measures in every
condition and the only ones comparable across in-domain, crop-shift and
disease-shift evaluation. Both are reported, not Dice alone, following Müller et
al. (2022). Boundary metrics such as Boundary IoU (Cheng et al. 2021) score the
contour rather than the region, and contour quality is separate from the overlap
on which the severity proxy depends.

Dice is more sensitive to small overlaps, which is useful when the lesion is small. IoU is stricter and penalises over-segmentation more heavily. Reporting
only one would hide the other.

**Mean IoU.** Mean IoU over classes is reported in-domain only, following the
PlantSeg benchmark (Wei et al. 2026). Each class's IoU comes from a confusion
matrix pooled over the test set, averaged over every class with a non-zero union,
background included. Under shift the held-out class is present in the ground truth
but cannot be predicted by a closed-set head, so its IoU is exactly zero and would
drive the mean down by construction. Mean IoU is therefore not reported under
shift; the class-agnostic foreground metrics carry the cross-crop comparison.

**Severity.** The severity proxy is scored with mean absolute error (MAE) and the
coefficient of determination (R²) between predicted and true values, computed per
image.

**Baseline.** The formal baseline predicts the held-out crop's mean severity. A
constant predictor has R² = 0 by construction, so an R² below zero means the model
is worse than guessing that crop's average. MAE is compared with the baseline's
mean absolute deviation.

The baseline is deliberately weak. A constant predictor cannot use the image, so
any model that cannot beat it has no usable signal. The comparison is therefore a
floor, not a competitor. Reporting it per crop prevents a pooled average from
hiding a crop where the model fails.

**Agreement.** Lin's concordance correlation coefficient (CCC) is reported
alongside R² because R² divides by the test set's severity variance. CCC
factorises into precision (Pearson r), a scale shift and a location shift, so it
separates a mis-scaled model from an imprecise one. Reporting MAE, R² and CCC
together prevents a single metric from carrying the claim.



## 3.8 Uncertainty and referral (RQ4)

For the trained cross-crop models, two scores are computed per image: predictive
entropy and the negative maximum softmax probability (MSP). A Monte-Carlo dropout
variance is also computed where the architecture provides enough dropout layers.
These scores rank predictions by uncertainty. They are evaluated
in two ways. First, they are used as an out-of-domain detector, with the area under
the receiver-operating-characteristic curve (AUROC) against the unseen-crop label.
Second, they are used as a referral rule, with risk–coverage curves that trade the
fraction of images sent for human review against the severity error that remains.
Section 5.22 reports both uses, and defines the referral precision, the retained-
image mean absolute error and the random and oracle reference points.

Predictive entropy summarises the whole softmax distribution and is high when the
model is uncertain across several classes. The negative maximum softmax
probability focuses on the top class and is high when the model's preferred class
is weak. A Monte-Carlo dropout variance adds a sample-based estimate where the
architecture provides enough dropout. The three scores are correlated but not
identical, and the referral analysis asks whether any of them ranks the severe
errors highly enough to be useful.

## 3.9 Statistical analysis

The headline shift estimates carry bootstrap intervals. A comparative claim is
made only when the interval or paired test supports it. Per-crop and ablation
tables report point estimates with fold-level spread. Three features of the design
constrain the tests. Images are nested within crop and disease, so they are not
independent. The number of folds is small: 14 crops and 49 clean diseases.
Severity is a proxy rather than a measured quantity.

**Intervals.** Fold-level means, such as mean foreground Dice over the held-out
crops, are reported with percentile bootstrap confidence intervals (Efron
1979). The bootstrap resamples folds with replacement (5,000 draws),
because two photographs of the same disease are not independent evidence.
Image-level quantities are bootstrapped by resampling images within their class.

Fold-level and image-level intervals answer different questions. An image-level
interval describes another image from the same crop; a fold-level interval
describes generalisation to a new crop. The thesis reports the fold-level interval
because the claim is about crops, not images.

**Comparisons.** When two conditions share folds, such as the in-domain oracle and
the leave-one-crop-out run on the same crop, the difference is tested with the
paired Wilcoxon signed-rank test (Wilcoxon 1945). The median difference is reported
alongside the mean. Because many diseases are examined at once, p-values are read
with the effect size and interval rather than as a decision rule. Where a family of
tests is reported together, the Benjamini–Hochberg false-discovery-rate correction
is applied (Benjamini and Hochberg 1995) and the adjusted value is reported with
the raw one.

A result that is significant in one fold and absent in the others is described as
heterogeneous, not as a discovery.

**Agreement as well as correlation.** Severity is compared with the truth using
Bland–Altman limits of agreement (Bland and Altman 1986). These show the direction
of the error, that is, whether the model over- or under-reports, which R²
conceals. Calibration is summarised by the slope and intercept of the regression
of true on predicted severity, the expected calibration error, and the Brier
score. Section 5.17 reports all three, together with Lin's concordance correlation
(Lin 1989). A trivial predictor that labels every pixel diseased provides a floor
for localisation.

**Disease shift.** The leave-disease-out sweep holds out one disease at a time
while keeping its crop in training. Nine crops have only one disease, so holding
out that disease also removes the crop from training. Those nine folds are
crop-and-disease holdouts rather than clean disease-shift folds and are excluded
from the disease-shift estimate, leaving 49 folds.

**Software.** Training used PyTorch (Paszke et al. 2019), with NumPy (Harris et
al. 2020), SciPy (Virtanen et al. 2020), scikit-learn (Pedregosa et al. 2011) and
Albumentations (Buslaev et al. 2020). The resolved versions and hardware are listed
in Appendix C.

Three threats to validity remain. Internal validity is protected by the fixed
recipe and the frozen splits, but it is limited by the single seed per
configuration. The fold-to-fold spread is reported, but the seed-to-seed spread
is not.
External validity is limited by PlantSeg: the corpus is visible-range,
field-captured and dominated by a few crops, so the result may not transfer to
greenhouse imagery or to crops with different leaf geometry. Construct validity
is limited by the severity proxy, which measures image-relative diseased pixels
rather than leaf area or yield. These threats do not invalidate the comparison,
but they bound what it can claim.

Of the three, the single-seed limitation is the most important for the precision of
the headline estimate, because it is the one that the fold-level interval cannot
capture.

## 3.10 Summary

The methodology is deliberately plain: one corpus, one training recipe, four
architectures, two hold-out protocols and a fixed set of class-agnostic and
severity metrics, with intervals attached to every claim. The next chapter
describes the corpus on which this pipeline operates.
