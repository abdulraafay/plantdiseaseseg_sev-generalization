# Supervisor progress update — email draft

**Subject:** Quick update on the PlantSeg work

---

Hi [Supervisor],

Sorry I missed you on the call — here's where things stand, so you're not left
guessing.

The short version: the model is good at finding disease on the crops it was
trained on, and it still finds disease on a brand-new crop. But once the crop is
new, it loses the ability to say *how bad* the disease is. That's the main result,
and it's held up consistently.

For orientation, here are the experiments, numbered in the order I ran them:

| ID | What it does | Status |
|---|---|---|
| E1–E4 | four models trained and tested on the same crops (U-Net, DeepLabV3+, SegFormer, ConvNeXt-B) | done |
| E5 | hold out one whole crop at a time (14 crops) — the main cross-crop test | done |
| E6 | the same cross-crop test with a stronger model (9 crops) | done |
| E7 | "oracle" control: a model that has also seen the held-out crop | done |
| E8 | hold out one disease at a time, its crop still seen | running |
| E9 | test whether random image changes (augmentation) help | next |
| E10 | pretrained vs from-scratch training | next |
| E11 | pretrain on plant images first | next |
| E12 | let the model flag its own unsure cases | next |

The data needs a quick word. PlantSeg is scraped from the web, so it reuses the
same photo under different labels. I removed those duplicates by matching image
fingerprints (a 64-bit dHash) and confirming with a pixel-level difference check
(MAD ≤ 1), which took out 328 images and left 7,446. I then kept only crops with
at least two diseases of at least 50 images each, and only diseases with at least
50 images — giving 14 crops and 58 disease classes. Everything below is trained
and tested on that trimmed set.

On the crops it was trained on, everything works. All four models find the
disease well (overlap with the true diseased area, 0.74–0.81) and give reliable
severity numbers (R² 0.65–0.78):

| model | fg Dice | mIoU | MAE | R² |
|---|---|---|---|---|
| U-Net / ResNet-34 | 0.738 | 0.314 | 0.076 | 0.662 |
| DeepLabV3+ / ResNet-50 | 0.771 | 0.405 | 0.076 | 0.648 |
| SegFormer / MiT-B2 | 0.808 | 0.470 | 0.066 | 0.706 |
| ConvNeXt-B | 0.813 | 0.492 | 0.055 | 0.784 |

Then I held out one whole crop at a time — 14 crops, DeepLabV3+. Finding the
disease still works (0.77 → 0.65), but the severity number falls apart
(R² 0.65 → 0.13). On four of the fourteen crops it was actually worse than just
guessing that crop's average. And it isn't random: whether the model over- or
under-reports severity is predicted by how it segments — when it misses disease
pixels, it under-reports. That held in all 23 runs I've checked.

A stronger model (ConvNeXt-B) halves the severity loss and fixes all four failing
crops, but it doesn't remove the systematic under-reporting.

I also ran two controls. The "oracle" — a model that has also seen the held-out
crop — shows that Zucchini and Grape are simply hard crops, while Garlic and
Wheat fail because the crop is new. And holding out a single disease, keeping its
crop, is much gentler than holding out the whole crop (R² 0.45 vs 0.13). So it's
really the new crop's appearance that hurts.

Right now the disease hold-out (E8) is running. After it: E9 (does augmentation
help?), E10 (pretrained vs from scratch), E11 (pretrain on plant images), then
E12 (letting the model flag its own unsure cases). For E12 I'll retrain the main
cross-crop model and run it on that.

Happy to walk you through the figures whenever suits.

Best,
Raafay
