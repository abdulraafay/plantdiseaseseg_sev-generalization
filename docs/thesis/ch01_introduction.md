# Chapter 1 — Introduction

## 1.1 Motivation

Plant diseases are a persistent constraint on food production. Estimates put the
annual global yield loss at 20–40%, and the response to an outbreak is only as
good as the assessment that precedes it: a grower who over-estimates severity
sprays unnecessarily, while one who under-estimates it delays treatment. A
system that could look at a photograph of a plant and report *how much* of it is
affected would therefore be directly useful.

Deep segmentation models are now good at the first half of this problem. Given
enough labelled images of a crop, a network such as U-Net, DeepLabV3+, SegFormer
or ConvNeXt can outline diseased tissue with high overlap. The second half — the
*quantity* — is less well studied. Most published systems stop at detection or
classification: they answer "is this leaf diseased?" rather than "what fraction
of this image is diseased?".

## 1.2 The problem this thesis addresses

The difficulty is not accuracy on the crops a model was trained on. It is what
happens when the model meets a crop it has never seen. Agricultural imagery is
visually heterogeneous — leaf shape, colour, venation, background and lighting
all change between species — so a model trained on fourteen crops and deployed
on a fifteenth is operating under a domain shift. Whether that shift harms
*disease localisation* and whether it harms the *severity estimate* are two
separate questions, and this thesis treats them separately.

A second, methodological problem sits underneath. Public plant-disease datasets
are commonly scraped from the web, and the same photograph frequently appears
several times under different labels. If duplicates are left in place, a random
train/test split can place a near-copy of a test image in the training set, and
the reported accuracy is inflated by memorisation rather than generalisation.
Any claim about cross-crop generalisation is only credible if this is dealt with
first.

## 1.3 Research questions

- **RQ1.** How accurately do segmentation models localise disease on the crops
  they were trained on?
- **RQ2.** How reliably do the same models estimate the severity *proxy* on
  those crops?
- **RQ3.** When a whole crop is held out, does generalisation fail for
  localisation and for the severity proxy in the same way, or differently?
- **RQ4.** Can the model identify the predictions on which it is likely to be
  unreliable, so that a human can review them?

## 1.4 Contributions

1. A cleaned version of the PlantSeg dataset in which near-duplicate images are
   removed by a two-stage fingerprint-and-pixel test, and crops and diseases
   below a minimum support are filtered out.
2. A controlled comparison of four architectures (U-Net, DeepLabV3+,
   SegFormer, ConvNeXt-B) under a common training recipe, reported in-domain and
   under leave-one-crop-out cross-validation.
3. The central empirical finding: **cross-crop deployment preserves disease
   localisation but breaks the severity proxy**, and the breakage is strongly
   associated with segmentation error rather than with a constant bias.
4. Control experiments that separate "this crop is intrinsically hard" from
   "this crop is unseen", and an augmentation ablation.
5. An evaluation of uncertainty-based referral as a way to flag unreliable
   severity predictions.

## 1.5 Scope and definitions

Severity is defined throughout as an **image-relative disease-pixel-proportion
proxy**: the fraction of an image's pixels that are labelled diseased. It is a
proxy for disease severity, not a measurement of leaf-area affected, and the
distinction is maintained consistently. Where this thesis reports that severity
"degrades", it means that this proxy becomes a worse estimate of the visible
diseased fraction, not that a biological severity measurement was made.

Relationships between segmentation error and severity error are described as
*associations*. Correlation is not presented as proof of causation.

## 1.6 Thesis structure

Chapter 2 reviews the relevant literature. Chapter 3 describes the dataset and
the duplicate-removal procedure. Chapter 4 sets out the methodology: the
architectures, the training recipe, the LOCO protocol and the metrics.
Chapter 5 reports the in-domain results (RQ1, RQ2). Chapter 6 reports the
cross-crop results (RQ3) with the per-crop analysis and the formal baseline.
Chapter 7 discusses what the results mean. Chapter 8 concludes and outlines
future work.
