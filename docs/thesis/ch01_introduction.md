# Chapter 1 — Introduction

## 1.1 Background of the Study

Plant diseases reduce harvests every year. Across five major crops, pathogens and
pests are estimated to remove roughly 8–41% of potential yield (Savary et al.
2019), and the size of the response depends on how
accurately the problem is assessed. A grower who overestimates severity may spray when it is not needed. One who underestimates it may delay treatment. A system that could
examine a photograph and estimate how much of the plant is affected would
therefore have direct practical value.

Deep segmentation models address the first part of this task. Given enough
labelled images of a crop, a network such as U-Net (Ronneberger et al. 2015),
DeepLabV3+ (Chen et al. 2018), SegFormer (Xie et al. 2021) or ConvNeXt (Liu et
al. 2022) can outline diseased tissue. The second part, estimating the amount, is
the focus of this thesis. Many published systems stop at detection or
classification and answer whether a leaf is diseased, rather than what proportion
of the image is diseased (Mohanty et al. 2016; Singh et al. 2020).

Severity is not a cosmetic addition to a diagnosis. It determines whether a crop
is worth treating, which product and dose are appropriate, and whether a field
should be destroyed or harvested. Resistance breeding and fungicide trials measure the same quantity. A label that says "diseased" cannot support those
decisions, because a single lesion and a fully affected leaf demand different
responses. The gap between detection and quantification is therefore practical. Bock et al. (2020) show that even trained assessors estimate severity with substantial bias and variability when they score the same leaf. That result sets a sober benchmark for any automated system: the target is not perfect agreement with a latent truth, but agreement good enough to support a decision. Chiang and Bock (2021) make the same
point about ordinal scales, where the distance between adjacent categories is not
constant.

## 1.2 Problem Statement

The main difficulty is not accuracy on crops the model has already seen. The difficulty appears when the model is applied to a crop it has never encountered.
Agricultural images vary considerably between species: leaf shape, colour, vein
pattern, background and lighting all differ (Barbedo 2016, 2018). A model trained
on one group of crops and deployed on another therefore faces a shift in the
input distribution (Ben-David et al. 2009).
Whether this shift harms disease localisation and whether it harms the severity
estimate are separate questions, and the thesis examines them separately.

The shift has two components. Covariate shift changes the appearance of the input
while the disease concept stays the same: a different leaf shape, background or
camera. Concept shift changes the relationship between appearance and label: the
same visual pattern can indicate a different disease in a different species. A
whole-crop holdout contains both, because the model loses the crop's appearance
and its diseases. The thesis therefore also holds out a disease while keeping
its crop, so that the two mechanisms are not confounded as they would be under a
random split.

Localisation and severity are also different statistical objects. A mask is judged
by overlap, which is forgiving when the predicted region is close to the true one.
A severity value is judged by the difference between two scalars, which is
unforgiving when the true value is small. A model can therefore appear successful
on Dice while its severity estimate is unusable for a low-severity image, because
a handful of misplaced pixels changes the fraction substantially. The reverse can
also occur: a mask that misses a small lesion can still produce a severity value
close to zero. This asymmetry is why the thesis reports both quantities and does
not treat one as a substitute for the other.

A second problem concerns the data. Public plant-disease datasets are often
collected by scraping the web, and the same photograph may appear several times
under different labels (Singh et al. 2020; Northcutt et al. 2021; Barz and
Denzler 2020). If duplicates remain, a random train/test split can place a
near-copy of a test image in the training set, so the reported accuracy reflects
memorisation instead of generalisation (Barz and Denzler 2020). Any claim about cross-crop generalisation
therefore depends on removing duplicates first.

## 1.3 Aim and Objectives

This thesis asks whether deep segmentation models, trained to localise plant
disease, remain reliable on a crop or a disease they have not seen.

The objectives are to:

1. Build a cleaned PlantSeg corpus in which near-duplicate images are removed and
   under-supported crops and diseases are filtered out.
2. Train and compare four segmentation architectures under a single common
   training recipe, so that differences reflect the model and not the setup.
3. Measure localisation accuracy in-domain and under crop and disease holdout
   (RQ1).
4. Measure severity accuracy in the same conditions, and relate its error to
   segmentation error (RQ2).
5. Compare augmentation and pretraining strategies under cross-crop shift
   (RQ3).
6. Evaluate whether the model can flag its own unreliable predictions (RQ4).

The objectives map onto the chapters. Objective 1 is addressed in Chapter 4,
objective 2 in Chapters 3 and 5, objectives 3 and 4 in Chapter 5, objective 5 in
Sections 5.13 and 5.15, and objective 6 in Section 5.22. Chapter 6 returns to the
objectives and states which are met, partly met or not met.

The four architectures represent four design families: a compact encoder–decoder, an
atrous multi-scale model, a transformer, and a modern convolutional backbone. If the
same pattern appears across all four, it cannot be attributed to one family. If it
appears in only one, the conclusion is conditional. The thesis therefore reports the
ranking and the cross-crop pattern separately, and uses ConvNeXt-B as a robustness
check rather than as the primary arm.

## 1.4 Research Questions

- **RQ1.** How accurately do segmentation models localise disease across the
  crops and diseases in the corpus, and how well does that localisation transfer
  to a crop or disease held out of training?
- **RQ2.** How reliably do the same models estimate the severity proxy across the
  corpus, and how well does that reliability transfer to a crop or disease held
  out of training?
- **RQ3.** Do augmentation and pretraining improve cross-crop generalisation?
- **RQ4.** Can the model identify unreliable or out-of-distribution predictions,
  so that a human can review them?

The four questions are ordered by dependency. RQ1 establishes whether the mask
survives the shift. RQ2 asks whether the quantity read from the mask survives it.
RQ3 asks whether the standard mitigations change either answer, and RQ4 asks
whether the remaining failure can be flagged. The order matters because a negative
answer to RQ1 would make RQ2 difficult to interpret, and a positive answer to RQ3
would change the practical reading of RQ2. The thesis reports RQ1 and RQ2 together
so that the two answers can be compared directly.

## 1.5 Scope of the Study

Throughout the thesis, severity means an image-relative disease-pixel-proportion
proxy: the fraction of an image's pixels that are labelled diseased. It is not the
leaf area affected, and when the thesis says that severity degrades it means that
this proxy becomes a poorer estimate of the visible diseased fraction, not that a
biological measurement was taken.

The relationship between segmentation error and severity error is presented as an
exact decomposition, not as a causal claim.

The study is limited to the PlantSeg corpus and to the crops and diseases that
pass the support filters described in Chapter 4. It does not attempt field
deployment, and severity is evaluated only through the image-relative proxy. The
study also makes three scope decisions. Lighting is not
analysed as a separate condition, because PlantSeg carries no illumination labels; the photometric augmentation rung is the closest available test. A SAM-based arm
is treated as future work (Section 2.4), and ConvNeXt-B serves as the strong
modern backbone instead. The four architectures are compared under one
matched protocol rather than against the benchmark's reported numbers, so the
comparison is internal and controlled.

Several conditions are excluded from the evaluation. The study does not model
temporal progression, because PlantSeg images are single time points. It does not
use multispectral, thermal or fluorescence imagery, because the corpus is
visible-range. It does not estimate yield loss, because no yield measurements
accompany the images. It does not evaluate leaf-relative severity, because the
masks do not separate leaf from background. The results therefore describe the
visible, image-relative quantity only.

## 1.6 Significance of the Study

1. A cleaned version of the PlantSeg dataset in which near-duplicate images are
   removed by a two-stage fingerprint-and-pixel test, and crops and diseases below
   a minimum support are filtered out.
2. A controlled comparison of four architectures (U-Net, DeepLabV3+, SegFormer
   and ConvNeXt-B) under a common training recipe, reported in-domain and under
   leave-one-crop-out cross-validation.
3. The central empirical finding: cross-crop deployment preserves disease
   localisation but breaks the severity proxy, and the breakage is strongly
   associated with segmentation error rather than with a constant bias.
4. Control experiments that separate a crop that is intrinsically hard from a
   crop that is unseen, together with an augmentation ablation.
5. An evaluation of uncertainty-based referral as a way to flag unreliable
   severity predictions.

These contributions are connected. The cleaned corpus makes the comparison
possible, the controlled comparison makes the cross-crop result interpretable, and
the mechanism analysis explains why the result occurs. The controls rule out the
obvious alternatives, while the uncertainty analysis asks whether the failure can
be managed in practice. Taken together, they shift the question from whether
segmentation works on plant disease to which part of the pipeline survives a new
crop, and what a user should do when it does not.

## 1.7 Structure of the Study

Chapter 2 reviews the relevant literature and identifies the gap. Chapter 3 sets
out the research methodology: the design, the four architectures, the training
recipe, the hold-out protocols, the metrics and the statistical treatment.
Chapter 4 describes and analyses the corpus, including the source data, the
two-stage duplicate test, the support filter, the frozen splits and an
exploratory analysis of the severity proxy. Chapter 5 reports and discusses the
results for RQ1–RQ4, and Chapter 6 draws the conclusions, states the contribution
and sets out future work.

The argument can be followed from the abstract, Section 1.2 and Section 5.6
alone. Chapters 3 and 4 are detailed because the cleaning and evaluation choices
determine what the later numbers mean.
