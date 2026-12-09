# Chapter 4 — Analysis

This chapter describes the corpus and the preparation it required before any
model was trained. It reports the source data, the two-stage duplicate test, the
support filter, the frozen splits, the construction of the severity proxy and an
exploratory analysis of the resulting distribution. The methodology that operates
on this corpus is set out in Chapter 3. The results are reported in Chapter 5.

## 4.1 Introduction

Two properties of the data shape what follows. The images were collected from the
web rather than from a controlled capture, so duplicates occur and the corpus
varies in background, lighting, camera and scale. Disease classes are also
unevenly supported. Both properties have to be handled before a generalisation
claim can be made.

## 4.2 Dataset description

PlantSeg (Wei et al. 2026) is an in-the-wild dataset of plant-disease images
with expert-verified pixel masks. The version of record contains 7,774 images across 34
host plants and 115 plant–disease categories, collected from the web, with no controlled
capture setup. A later 115-class variant, PlantSeg115, contains 11,458 images (Zhang et al.
2026). This thesis uses the 7,774-image v7 release because it is the public release with the
official split and the version audited by Wei et al. (2026). The images therefore vary in
background, lighting, camera, leaf orientation and scale. That variability is what makes the cross-crop question
meaningful, and it is also why the data needs cleaning.

## 4.3 Data preparation

### 4.3.1 Duplicate removal

Because the images are scraped, the same photograph can appear more than once,
sometimes under different labels. If left in place, a near-duplicate of a test
image can land in the training set and inflate every reported number. The cleaning
therefore ran in two stages.

**Stage 1: perceptual fingerprint.** Each image is reduced to a 64-bit difference
hash (dHash): greyscale, downsampled to a 9×8 grid, with each pixel compared with
its right-hand neighbour. Images whose hashes fall within a small Hamming distance
are duplication candidates. The hash is fast and robust to resizing and mild
compression, but it is only a candidate test, because it can fire on different
images that share a coarse layout.

**Stage 2: pixel-level confirmation.** Each candidate pair is confirmed by
comparing the images directly and requiring a mean absolute difference (MAD) of
no more than 1 grey level. Only pairs that pass both stages are treated as
duplicates.

This removed **328 images**, leaving **7,446**.

### 4.3.2 Support filtering

Sparse classes make both training and evaluation unstable. A disease with a
handful of images cannot be learned, and a class measured on a handful of images
produces an interval too wide to interpret. The cleaned set was therefore filtered
to diseases with **at least 50 images**. No crop was removed at this stage,
because a single-disease crop is still usable as a leave-disease-out fold.

The filter retained **5,868 images**, **23 crops** and **58 disease classes**.
Including the background class, the segmentation problem has 59 classes. Of the 23
crops, **14 contain at least two diseases** and therefore support leave-one-crop-out evaluation. The remaining nine are single-disease crops and
appear only in the leave-disease-out sweep.

### 4.3.3 Splits

Three split families are used.

- **Standard split.** A random train/validation/test partition within the filtered
  set (4,083 / 632 / 1,153 images, approximately 70:11:19), used for the in-domain
  experiments (RQ1, RQ2).
- **Leave-one-crop-out (LOCO).** For each of the 14 multi-disease crops in turn,
  that crop is removed from training entirely and used as the held-out test set,
  while the model trains on the remaining crops. This is the primary cross-crop
  protocol (RQ1, RQ2).
- **Leave-disease-out (LDO).** For each disease in turn, that disease is removed
  from training while its crop remains, which isolates the effect of an unseen
  disease from that of an unseen crop.

All splits were frozen and recorded before the corresponding experiments were run,
so the test sets were never used for model selection. Table 4.1 gives the size of
the standard split.

Table 4.1 — Size of the frozen standard split.
| partition | images |
|---|---|
| training | 4,083 |
| validation | 632 |
| test | 1,153 |
| total | 5,868 |

### 4.3.4 Severity proxy

For every image the severity proxy is the fraction of pixels labelled diseased.
The proxy is image-relative and is not normalised by leaf area. It estimates the
visibly diseased proportion of the image, which is not a biological severity
measurement. This limitation applies throughout the rest of the thesis.

## 4.4 Exploratory analysis

### 4.4.1 Class composition and imbalance

The 5,868 images were distributed unevenly. Per-disease support ranged from **50
images** (Rice blast) to **321** (Citrus canker), with a median of **87**. Wheat
alone supplies 1,080 images, while nine crops supply a single disease each. The 14
multi-disease crops account for 5,213 images. The nine single-disease crops account for the remaining 655.

This imbalance is why the evaluation reports per-class and per-crop results rather
than one pooled average, and why the cross-crop protocol holds out a whole crop. A
random split would leave the same crop, and the same appearance, on both sides of
the boundary.

### 4.4.2 Severity distribution

The severity proxy is right-skewed. Across the 5,868 images the mean is **0.220**
and the median **0.143**, with an interquartile range of **0.060–0.311**. In
total, **20.4 %** of images have less than 5 % diseased pixels, and **11.7 %**
have more than half the image diseased. The distribution therefore contains both
near-healthy and heavily affected images, but most of the mass sits at low
severity.

This matters for interpretation. R² divides by the variance of the test set, so a
fold whose severities are tightly clustered can produce a low or negative R² even
when the predictions are close in absolute terms. Chapter 5 therefore reports MAE
and Lin's CCC alongside R², and the per-crop analysis reports the mean true
severity of each fold.

## 4.5 Data visualisation

Figure 4.1 shows the two distributions that drive the design: the severity
histogram and the per-crop image counts.

![Figure 4.1 — The analysis corpus: (a) distribution of the severity proxy across the 5,868 images in the frozen standard split; (b) images per crop.](../figures/dataset_overview.png)

Panel (a) confirms the right skew and the low-severity mass. Panel (b) shows why
the per-crop results cannot be read as equally weighted evidence, since Wheat
alone contributes more images than the five smallest crops combined.

## 4.6 Summary

The corpus used in this thesis is a cleaned, support-filtered version of PlantSeg:
5,868 images, 23 crops and 58 disease classes, of which 14 crops support
leave-one-crop-out evaluation. Duplicate removal deleted 328 images, and the
support filter guarantees at least 50 images per disease. The severity proxy is
right-skewed and concentrated at low values, which is why the results chapter
reports absolute error and agreement alongside R². Chapter 5 applies the
methodology of Chapter 3 to this corpus.
