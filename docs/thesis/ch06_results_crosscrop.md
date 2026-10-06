# Chapter 6 — Results: Cross-Crop Generalisation

*This chapter answers RQ3. Severity is the image-relative disease-pixel-proportion
proxy throughout. The baseline predicts the held-out crop's mean severity; it
has R² = 0 by construction, so a negative R² means the model is worse than
guessing that crop's average.*

## 6.1 The headline: localisation survives, severity does not

Holding out a whole crop degrades disease localisation only modestly, but
degrades the severity proxy severely. On the primary backbone (DeepLabV3+,
14 crops, A2) foreground Dice falls from 0.77 in-domain to **0.654**, while the
severity R² falls from 0.65 to **+0.128**.

| experiment | crops | foreground Dice | foreground IoU | MAE | R² | folds with R² < 0 |
|---|---|---|---|---|---|---|
| E5 — DeepLabV3+, A2 | 14 | 0.654 ± 0.063 | 0.489 ± 0.069 | 0.103 | +0.128 ± 0.366 | 4 |
| E6 — ConvNeXt-B, A2 | 9 | 0.714 ± 0.064 | 0.560 ± 0.080 | 0.085 | +0.347 ± 0.237 | 0 |
| E9 — DeepLabV3+, A0 | 6 | 0.703 ± 0.047 | 0.544 ± 0.056 | 0.086 | +0.346 ± 0.167 | 0 |

![Figure 6.1 — In-domain versus cross-crop performance.](../figures/fig03_in_domain_vs_loco.png)

The two behaviours are not merely different in size; they are different in
kind. Localisation loses a few points of overlap but remains usable. The
severity proxy stops tracking the truth: the mean R² of +0.128 is close to
useless, and its spread (±0.366) is larger than its mean.

## 6.2 Formal baseline comparison

The claim that some crops fall below a trivial predictor is made precise by the
crop-mean baseline. Because a constant predictor has R² = 0, the sign of the
model's R² is exactly the verdict: negative means worse than the baseline.

**Four of the fourteen crops are worse than predicting the crop's mean
severity**: Garlic (R² −0.705), Zucchini (−0.345), Wheat (−0.296) and
Grape (−0.061). On these crops the model's severity estimate is not merely
noisy — it carries less information than the crop's own average.

## 6.3 Per-crop analysis

The full per-crop breakdown for the primary backbone, ordered by severity R²:

| held-out crop | n | fg Dice | fg IoU | MAE | R² | bias | mean GT | mean pred | vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| Garlic | 158 | 0.599 | 0.427 | 0.076 | −0.705 | +0.026 | 0.107 | 0.133 | worse |
| Zucchini | 264 | 0.661 | 0.494 | 0.202 | −0.345 | +0.076 | 0.333 | 0.409 | worse |
| Wheat | 1080 | 0.542 | 0.371 | 0.122 | −0.296 | −0.046 | 0.185 | 0.139 | worse |
| Grape | 391 | 0.598 | 0.426 | 0.126 | −0.061 | −0.078 | 0.230 | 0.152 | worse |
| Potato | 136 | 0.708 | 0.548 | 0.053 | +0.115 | +0.021 | 0.114 | 0.135 | better |
| Tomato | 644 | 0.623 | 0.453 | 0.090 | +0.141 | −0.008 | 0.175 | 0.167 | better |
| Banana | 339 | 0.573 | 0.402 | 0.148 | +0.169 | −0.133 | 0.273 | 0.140 | better |
| Soybean | 469 | 0.732 | 0.577 | 0.150 | +0.191 | −0.121 | 0.382 | 0.261 | better |
| Citrus | 414 | 0.595 | 0.423 | 0.050 | +0.206 | −0.017 | 0.095 | 0.078 | better |
| Apple | 399 | 0.661 | 0.494 | 0.068 | +0.333 | −0.003 | 0.137 | 0.134 | better |
| Cucumber | 372 | 0.740 | 0.587 | 0.138 | +0.347 | +0.038 | 0.341 | 0.379 | better |
| Peach | 279 | 0.685 | 0.521 | 0.078 | +0.403 | −0.059 | 0.193 | 0.134 | better |
| Corn | 419 | 0.723 | 0.566 | 0.092 | +0.540 | −0.031 | 0.256 | 0.225 | better |
| Coffee | 188 | 0.711 | 0.552 | 0.048 | +0.757 | −0.028 | 0.136 | 0.108 | better |

![Figure 6.2 — Severity R² per held-out crop.](../figures/cross_crop_r2_by_crop.png)

## 6.4 Qualitative examples

The numbers above say the severity proxy degrades; these panels show what that
looks like. The five examples are drawn from the ConvNeXt-B arm, which covers
the crops whose severity R² went negative on the primary backbone. Being the
strongest arm, it shows the *milder* version of the failure.

![Figure 6.3 — Qualitative examples: input, ground truth and prediction for a good case, a moderate failure, a severe failure, a case where severity works, and a case where it is unreliable.](../figures/qualitative_panel.png)

- **Good case (Corn, foreground Dice 0.995).** A large, well-defined lesion is
  found almost exactly, and the severity proxy is 0.902 against a true 0.897.
- **Moderate failure (Grape, Dice 0.390).** The model finds only part of the
  diseased region and under-reports (0.067 against 0.118).
- **Severe failure (Zucchini, Dice 0.223).** The model over-segments badly,
  labelling 0.932 of the image as diseased against a true 0.117 — an
  over-report of nearly eight-fold.
- **Severity works (Tomato, Dice 0.986).** On a substantial lesion the model is
  near-exact (0.615 against 0.604).
- **Severity unreliable (Wheat, Dice 0.454).** The model misses diseased tissue
  and under-reports (0.084 against 0.285).

The two failure modes are visible directly: over-segmentation goes together
with over-reporting (Zucchini), and under-segmentation with under-reporting
(Wheat). This is the visual form of the association discussed in Section 6.7.

## 6.5 What distinguishes the failing crops

The four failing crops do not share a single obvious visual property, and the
failure is not simply "low severity": Garlic has the lowest mean severity
(0.107) but so does Citrus (0.095), which succeeds. Two patterns are visible.

- **Garlic** has by far the lowest foreground Dice (0.599) *and* the worst R²
  (−0.705). It is a case where localisation itself is poor.
- **Wheat** has the largest test set (1,080 images) and a low foreground recall
  (0.474): the model misses diseased tissue and under-reports severity
  (bias −0.046).
- **Zucchini** over-reports severity badly (bias +0.076 on a mean of 0.333) and
  has high MAE (0.202); its Dice is mid-range, so the error is not purely
  localisation.
- **Grape** is a borderline case (R² −0.061) with a negative bias (−0.078) and
  moderate Dice.

So the failing crops are heterogeneous: the common thread is not their
appearance but the fact that the model's error on them is *unstructured* — it
does not simply scale the severity up or down.

## 6.6 Is the behaviour consistent across models?

Repeating the protocol with the stronger ConvNeXt-B backbone on nine crops
changes the conclusion materially:

| crop | DeepLabV3+ R² (E5) | ConvNeXt-B R² (E6) |
|---|---|---|
| Garlic | −0.705 | +0.228 |
| Zucchini | −0.345 | +0.002 |
| Wheat | −0.296 | +0.072 |
| Grape | −0.061 | +0.114 |
| Apple | +0.333 | +0.441 |
| Potato | +0.115 | +0.457 |
| Soybean | +0.191 | +0.534 |
| Tomato | +0.141 | +0.538 |
| Corn | +0.540 | +0.734 |

ConvNeXt-B **removes all four negative-R² cases** and lifts every crop. The
direction of the cross-crop effect is therefore consistent across architectures
— severity generalises worse than localisation on both — but its *magnitude* is
architecture-dependent: a stronger backbone substantially mitigates it without
eliminating the systematic under-reporting.

## 6.7 The mechanism: segmentation error, not a constant offset

Across the runs checked, whether the model over- or under-reports severity is
predicted by how it segments: when the model misses diseased pixels (low
recall), it under-reports, and when it hallucinates disease (low precision), it
over-reports. The relationship between the precision/recall imbalance and the
severity bias is strong (r ≈ +0.95 across the folds examined).

This is reported as a **strong association**, not as proof of causation: the
analysis shows that segmentation error and severity error move together, and is
consistent with segmentation error *contributing to* severity degradation, but
does not isolate it experimentally.

![Figure 6.4 — Predicted versus actual severity proxy, pooled over the held-out crops.](../figures/cross_crop_severity_scatter.png)

![Figure 6.5 — Precision/recall imbalance versus severity bias.](../figures/fig05_precision_recall_bias.png)

## 6.8 Augmentation

Comparing the three augmentation rungs on the same six held-out crops:

| rung | foreground Dice | foreground IoU | MAE | severity R² |
|---|---|---|---|---|
| A0 (none) | 0.703 | 0.544 | 0.086 | +0.346 |
| A1 (geometric only) | 0.685 | 0.523 | 0.093 | +0.273 |
| A2 (geometric + photometric) | 0.674 | 0.511 | 0.096 | +0.210 |

The ordering is monotone — A0 > A1 > A2 on every metric — and it holds for
every crop but Apple. Adding augmentation therefore *hurts* both localisation
and severity under cross-crop shift, and the same ordering holds in-domain
(E2a A0 0.800 > E2b A1 0.777 > E2 A2 0.771). This is reported as an ablation
result, not as a headline; its value is to close off an intuitive mitigation,
since more visual variation does not buy cross-crop robustness here.

## 6.9 Controls

Two controls separate "hard crop" from "unseen crop".

- **Oracle.** A model that has also seen the held-out crop shows that Zucchini
  and Grape are intrinsically hard, whereas Garlic and Wheat fail *only when*
  the crop is unseen — their difficulty is attributable to the shift rather than
  to the crop itself.
- **Leave-disease-out.** Holding out a single disease while keeping its crop is
  far milder than holding out the crop: severity R² ≈ 0.45 versus 0.13. The
  damage is therefore associated mainly with the unseen crop's appearance rather
  than with an unseen disease.

## 6.10 Pretrained versus from-scratch

The transfer rung asks whether the pretrained representation is what carries
the result. A model trained from random initialisation under the identical,
compute-matched schedule performs far worse on both axes, in-domain and
cross-crop alike.

| setting | arm | foreground Dice | foreground IoU | MAE | R² |
|---|---|---|---|---|---|
| in-domain | ImageNet (T1) | 0.771 | 0.627 | 0.076 | +0.648 |
| in-domain | from scratch (T0) | 0.607 | 0.436 | 0.176 | −0.508 |
| cross-crop (6 folds) | ImageNet (T1) | 0.674 | 0.511 | 0.096 | +0.210 |
| cross-crop (6 folds) | from scratch (T0) | 0.532 | 0.369 | 0.177 | −1.610 |

Cross-crop, the from-scratch model is worse than the crop-mean baseline on
**all six** folds (R² −1.610), and even in-domain its severity R² is negative.
ImageNet pretraining is therefore not a marginal convenience here: it is what
makes the severity proxy usable at all.

**Caveat.** Both arms run the same 20,000-iteration schedule — the
compute-matched design used throughout the thesis. A from-scratch model is
likely to need more iterations to converge, and its training loss stayed far
above the pretrained arm's, so this comparison conflates "no pretraining" with
"not yet converged". The defensible claim is that **under a compute-matched
schedule, from-scratch training does not reach the pretrained model's
performance** — not that pretraining is necessary in principle.
