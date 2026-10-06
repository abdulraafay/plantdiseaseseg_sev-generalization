# Chapter 3 — Dataset and Preprocessing

## 3.1 The PlantSeg dataset

PlantSeg is an in-the-wild dataset of plant-disease images with expert-verified
pixel masks. The version used here contains 7,774 images spanning 115
plant–disease categories, collected from the web rather than from a controlled
capture setup. The images therefore vary in background, lighting, camera, leaf
orientation and scale — which is precisely the variability that makes the
cross-crop question meaningful, and also the reason the data needs cleaning.

## 3.2 Duplicate removal

Because the images are scraped, the same photograph can appear more than once,
sometimes under different labels. Left in place, a near-duplicate of a test
image can land in the training set and inflate every reported number. The
cleaning therefore runs in two stages.

**Stage 1 — perceptual fingerprint.** Each image is reduced to a 64-bit
difference hash (dHash): the image is converted to greyscale, downsampled to a
9×8 grid, and each pixel is compared with its right-hand neighbour, giving 64
comparison bits. Images whose hashes fall within a small Hamming distance are
candidates for duplication. This is fast and robust to resizing and mild
compression, but it is a *candidate* test — it can also fire on genuinely
different images that share a coarse layout.

**Stage 2 — pixel-level confirmation.** Each candidate pair is confirmed by
comparing the images directly and requiring a mean absolute difference
(MAD) of no more than 1 grey level. Only pairs that pass both stages are treated
as duplicates.

This removed **328 images**, leaving **7,446**.

## 3.3 Filtering by support

Sparse classes make both training and evaluation unstable: a disease with a
handful of images cannot be learned, and a crop with a single disease cannot be
held out in a way that is meaningful. The cleaned set is therefore filtered to:

- crops with **at least two diseases of at least 50 images each**, and
- diseases with **at least 50 images**.

This yields **14 crops** and **58 disease classes**. Including the background
class, the segmentation problem has 59 classes.

## 3.4 Splits

Three split families are used.

- **Standard split.** A random train/validation/test partition within the
  filtered set, used for the in-domain experiments (RQ1, RQ2).
- **Leave-one-crop-out (LOCO).** For each of the 14 crops in turn, that crop is
  removed from training entirely and used as the held-out test set; the model
  trains on the remaining 13. This is the primary cross-crop protocol (RQ3).
- **Leave-disease-out (LDO).** For a set of diseases in turn, that disease is
  removed from training while its crop remains, isolating the effect of an
  unseen *disease* from that of an unseen *crop*.

All splits are frozen and recorded before the corresponding experiments are run,
so the test sets are never used for model selection.

## 3.5 Severity target

For every image the severity *proxy* is the fraction of pixels that are labelled
diseased. It is image-relative: it is not normalised by leaf area, and it should
be read as an estimate of the visibly diseased proportion of the image rather
than as a biological severity measurement. This limitation is carried through
the rest of the thesis.
