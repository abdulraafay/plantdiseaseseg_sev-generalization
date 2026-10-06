# Chapter 4 — Methodology

## 4.1 Architectures

Four architectures are compared under a common training recipe. Holding the
recipe fixed means any difference between them is attributable to the model.

| Arm | Architecture | Backbone |
|---|---|---|
| U-Net | encoder–decoder CNN with skip connections | ResNet-34 |
| DeepLabV3+ | atrous spatial pyramid + decoder | ResNet-50 |
| SegFormer | hierarchical transformer, no positional encoding | MiT-B2 |
| ConvNeXt-B | modern convolutional backbone | ConvNeXt-Base |

The U-Net is the cheap classical baseline; DeepLabV3+ is the reference model
used for the large sweeps; SegFormer represents the transformer family; and
ConvNeXt-B is included because it is the strongest family in the PlantSeg
benchmark and therefore guards against the conclusion being an artefact of one
backbone. Where ConvNeXt uses a different head, the head is held identical to
the DeepLabV3+ arm so that the *backbone* is the variable under test.

## 4.2 Training recipe

- Input resolution 512×512; batch size 8; automatic mixed precision.
- 20,000 iterations for every run, so a comparison is never confounded by a
  longer schedule.
- Loss: a sum of cross-entropy and Dice (`ce_dice`), with class weights capped
  at a maximum ratio of 15 and a Dice weight of 0.5.
- Optimiser: SGD with momentum and a warm-up-then-cosine schedule.
- Checkpoint selection uses the validation split of the *training* domain only,
  so the held-out crop is never used for model selection.
- Every run uses a fixed seed and writes a resolved configuration, an
  environment lock file and a status record, so any number can be reproduced.

## 4.3 Factors under study

**Augmentation rungs.** Three levels are compared:

- **A0** — no augmentation;
- **A1** — geometric only (flips, rotation, scale);
- **A2** — geometric plus photometric (brightness, contrast, gamma, colour
  jitter, blur, noise).

**Transfer rungs.** ImageNet-initialised weights (T1) versus random
initialisation (T0), to test how much the pretrained representation contributes.

## 4.4 Cross-crop protocol (LOCO)

For each crop in turn, the model is trained on the other thirteen crops and
evaluated on the held-out crop. The held-out crop contributes nothing to
training or to checkpoint selection. This is the operational definition of
"deployed on an unseen crop" used throughout, and it is stricter than a random
split because it removes the crop's appearance as well as its specific images.

The primary sweep holds out all **14 crops** with DeepLabV3+ (E5). A
**robustness sweep** repeats the protocol with ConvNeXt-B on **9 of the 14
crops** (E6) — the six that form the standard subset plus the three whose
severity R² was negative on the primary backbone. E6 is a *robustness check*,
not a replication of E5: it uses fewer crops because its purpose is to test
whether the strongest backbone changes the conclusion, not to re-measure the
same 14 numbers.

## 4.5 Metrics

**Localisation.** Foreground Dice and foreground IoU pool all diseased classes
and measure the overlap between predicted and true diseased regions. Mean IoU
and mean Dice are also reported over classes; the foreground versions are the
headline because they are not dominated by the many near-empty classes.

**Severity.** Mean absolute error (MAE) and the coefficient of determination
(R²) between the predicted and true severity proxy, computed per image.

**Baseline.** The formal baseline predicts the held-out crop's mean severity.
A constant predictor has R² = 0 by construction, so an R² below zero means the
model is *worse than guessing that crop's average*; MAE is compared against the
baseline's mean absolute deviation.

## 4.6 Uncertainty and referral (RQ4)

For the trained cross-crop models, two scores are computed per image: the
predictive entropy and the negative maximum softmax probability (MSP), together
with a Monte-Carlo dropout variance where the architecture provides enough
dropout layers. These score how likely a prediction is to be wrong. They are
evaluated as (i) an out-of-domain detector, using AUROC against the unseen-crop
label, and (ii) a referral rule, using risk–coverage curves that trade the
fraction of images sent for human review against the severity error that
remains.
