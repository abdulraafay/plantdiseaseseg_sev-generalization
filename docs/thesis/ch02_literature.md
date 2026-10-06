# Chapter 2 — Literature Review

*Draft scaffold. Section headings and the argument to make in each are fixed;
citations to be completed from the project bibliography. Claims are not
attributed until the source is verified.*

## 2.1 Plant-disease recognition from images

- Early work is classification: a leaf image is assigned to a disease class.
  Strong results are routine on curated, single-leaf, laboratory datasets.
- The gap: classification answers "which disease?" but not "how much?".
- Note the common datasets and their provenance, and the criticisms of
  scraped datasets (label noise, duplicates, background leakage).

## 2.2 From classification to segmentation and severity

- Semantic segmentation gives a per-pixel mask; severity follows as the
  diseased fraction of the image or of the leaf.
- Distinguish two severity definitions: *image-relative* (diseased fraction of
  the whole image) and *leaf-relative* (diseased fraction of the leaf only).
  This thesis uses the former and treats it as a proxy.
- Review severity-estimation papers and how they validate (or do not).

## 2.3 Segmentation architectures

- Encoder–decoder CNNs: U-Net and its descendants.
- Atrous/ASPP models: DeepLabV3+.
- Transformers: SegFormer; hierarchical attention without positional encoding.
- Modern convolutional backbones: ConvNeXt, and the finding that a
  well-tuned CNN can match transformers on segmentation.
- Promptable foundation models: SAM and its adaptation to medical and
  plant imagery (e.g. adapter-based multi-scale variants).

## 2.4 Domain shift and generalisation

- Define domain shift; the plant-imaging case (species, lighting, background).
- Leave-one-domain-out / leave-one-crop-out as the appropriate protocol.
- What is known about the gap between in-domain and out-of-domain performance,
  and why localisation and severity may fail differently.

## 2.5 Data leakage and duplicate removal in scraped datasets

- Near-duplicate images inflate random-split accuracy.
- Perceptual hashing (aHash/pHash/dHash) and pixel-level confirmation.
- Establish the methodological precedent for the two-stage test used here.

## 2.6 Uncertainty and referral

- MC-dropout, deep ensembles, and single-pass scores (entropy, MSP).
- Selective prediction / risk–coverage curves.
- The open question of whether these help when the shift is a new species.

## 2.7 Summary and gap

The literature establishes accurate in-domain segmentation and a mature set of
architectures. What is missing is a controlled study of whether *severity*,
as opposed to *localisation*, survives deployment on an unseen crop, together
with the diagnostic work to explain the failure. That gap is the subject of
this thesis.
