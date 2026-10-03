# Supervisor progress update — email draft

**Subject:** PlantSeg-Xfer progress update — in-domain results and cross-crop (LOCO) findings

---

Hi [Supervisor],

Sorry we couldn't connect on the call. A short update on where the project stands
(the deck and one-page handout are attached).

## The experiments, in plain words

| ID | What it does | Status |
|---|---|---|
| E1–E3, E12 | Four models trained and tested on the same crops | done |
| E4 | Hold out one whole crop at a time (14 crops) — the main cross-crop test | done |
| E13 | The same cross-crop test, with a stronger model, on 9 crops | done |
| E4c | "Oracle" control (model also trained on the held-out crop), no extra training | done |
| E4d | Hold out one disease at a time (its crop still seen) — LDO | running |
| E5 | Test whether random image changes (augmentation) help | next |
| E7 | Compare pretrained vs from-scratch training | next |
| E8 | Pretrain on plant images first | next |
| E9 | Let the model flag its own unsure cases (referral) | next |

## In-domain results (RQ1 & RQ2)

Four models, one training recipe, tested on 1,153 images from crops they had seen:

| model | fg Dice | mIoU | MAE | R² |
|---|---|---|---|---|
| U-Net / ResNet-34 | 0.738 | 0.314 | 0.076 | 0.662 |
| DeepLabV3+ / ResNet-50 | 0.771 | 0.405 | 0.076 | 0.648 |
| SegFormer / MiT-B2 | 0.808 | 0.470 | 0.066 | 0.706 |
| ConvNeXt-B | 0.813 | 0.492 | 0.055 | 0.784 |

Finding the disease (RQ1) and estimating how bad it is (RQ2) both work well when
the crop was seen in training. (fg Dice = overlap with the true disease area;
mIoU = the same, averaged over classes; MAE = average error in the severity number;
R² = how much of the true pattern the model captures.)

## Cross-crop results (RQ3)

Hold out one whole crop at a time (14 crops), DeepLabV3+/R50: the model still
finds the disease (fg Dice 0.77 → 0.65), but its severity number becomes
unreliable (R² 0.65 → 0.13). On 4 of the 14 crops it was worse than simply
guessing that crop's average severity.

## The failure has a clear cause

Whether the model over- or under-reports severity is predicted by *how it
segments*: when it misses disease pixels (precision higher than recall) it
under-reports. This held in **23 of 23 runs**. So the error is systematic, not
random noise.

## A stronger model helps, but only partly

ConvNeXt-B (9 crops) halves the severity loss and fixes all four failing crops,
but does not remove the systematic under-reporting.

## Two controls

- **Oracle** (model also trained on the held-out crop, no extra training): Zucchini
  and Grape are simply hard crops — the model fails even when trained on them.
  The rest fail because the crop is new.
- **Disease hold-out** (remove one disease, keep its crop): much milder than crop
  shift (R² 0.45 vs 0.13), so the new crop's appearance is the main cause.

## Running and next

The disease hold-out (LDO) is still running. The plan after that: **E5**
(augmentation), **E7** (pretraining), **E8** (pretrain on plant images), then
**E9** (the model flags its own unsure cases). For E9 we will retrain E4 (the main
model) and run it on that.

Best,
Raafay
