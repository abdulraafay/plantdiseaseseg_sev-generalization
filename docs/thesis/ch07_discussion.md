# Chapter 7 — Discussion

## 7.1 Localisation and severity generalise differently

The central finding is that cross-crop deployment is not one failure but two.
Localisation degrades gracefully: the model still finds diseased tissue on a
crop it has never seen, at foreground Dice around 0.65–0.71 against 0.77–0.81
in-domain. The severity proxy does not degrade gracefully: its R² collapses
from 0.65 to 0.13, and on four of fourteen crops it becomes worse than
predicting the crop's mean. A system that only reported a mask would look
largely successful on the same data; a system that reported the *fraction*
affected would be actively misleading.

This matters for how such systems are described. A headline accuracy figure
for localisation would conceal the fact that the downstream quantity of
practical interest has failed. The two metrics must be reported and interpreted
separately.

## 7.2 Why severity fails

Two candidate explanations are ruled out or weakened by the controls.

*It is not a constant offset.* If the model simply over- or under-estimated
severity by a fixed amount, MAE would rise but R² would remain positive; a
constant is removable by calibration. Instead R² goes negative, which means the
errors are not a shift but a loss of information.

*It is only partly the unseen disease.* Holding out a disease while keeping its
crop is much milder (R² ≈ 0.45 vs 0.13). The unseen disease is not the main
driver; the unseen crop's appearance is.

What remains is consistent with a **segmentation-driven** mechanism: the model's
severity error tracks its segmentation error. When it under-segments (low
recall) it under-reports; when it over-segments (low precision) it over-reports;
and the precision/recall imbalance predicts the direction of the bias strongly
(r ≈ +0.95). This is an association. It is consistent with segmentation error
contributing to severity degradation, but it does not by itself prove that
causal path, and it is stated as such.

A plausible reading is that severity is a *second-order* quantity. Localisation
asks "where is the disease?", to which a partly-transferable notion of "diseased
appearance" can generalise. Severity asks "how much?", which requires the model
to have calibrated the *extent* of diseased tissue on a species whose leaf
geometry it has never seen. A model can be approximately right about the first
and systematically wrong about the second.

## 7.3 The role of capacity

The stronger ConvNeXt-B backbone does not change the direction of the effect
but substantially changes its size: it lifts every held-out crop and removes all
four negative-R² cases. Capacity therefore buys robustness, but it does not
remove the systematic under-reporting that remains. The honest conclusion is
that a better model narrows the gap rather than closing it.

## 7.4 Augmentation does not help here

Adding augmentation, and especially photometric augmentation, *reduced*
performance in-domain and cross-crop alike (A0 > A1 > A2). The intuitive
hypothesis — that more visual variation should improve generalisation to a new
crop — is not supported by these results. This is an ablation finding and is
reported as such, not as a headline claim; its main value is to close off an
obvious mitigation.

## 7.5 Can the model flag its own failures? (RQ4)

Because the failure is not uniform, a model that could say "I am unsure about
this one" would be useful. The uncertainty analysis gives a moderate, positive
answer.

| arm | AUROC (entropy) | AUROC (MSP) | AUROC (variance) | spearman(entropy, |severity error|) |
|---|---|---|---|---|---|
| ConvNeXt-B (MC-dropout, 9 folds) | 0.664 ± 0.094 | 0.635 | 0.622 | 0.338 ± 0.144 |
| DeepLabV3+ (MC-dropout, 6 folds) | 0.697 ± 0.073 | 0.664 | 0.615 | 0.372 ± 0.080 |
| DeepLabV3+ (single pass, 6 folds) | 0.696 ± 0.075 | 0.666 | — | 0.369 ± 0.080 |

Three points stand out.

1. **The signal is real but moderate.** Predictive entropy detects the unseen
   crop at AUROC ≈ 0.66–0.70, and its correlation with the magnitude of the
   severity error is ≈ 0.34–0.37. It is far from a perfect detector.
2. **A single pass is as good as MC-dropout.** On DeepLabV3+, which has one
   dropout layer, the ten-pass MC estimate and the single-pass entropy agree to
   three decimals. Even on ConvNeXt, with many dropout layers, MC-dropout does
   not beat the plain score. The expensive procedure is not worth its cost here.
3. **Referral helps.** Sending the most-uncertain 5% of images for human review
   captures a set whose precision is 0.69 against a base rate near 0.40
   (roughly 1.7× enrichment), and at a 50% review budget the severity MAE falls
   by about 23%. It is a practical triage tool rather than a solution.

The signal is crop-dependent: Corn, Grape and Tomato are detected well, while
Garlic and Potato are near chance. Uncertainty is therefore a useful but
uneven safeguard.

## 7.6 Limitations

- **Severity is a proxy.** It is an image-relative diseased-pixel proportion,
  not a leaf-area measurement. All severity claims carry that qualification.
- **The baseline uses the held-out crop's mean**, which is an oracle quantity.
  It is the correct reference for "does the model beat a trivial predictor on
  this crop?", but it is not a deployable baseline.
- **Single seed.** The headline sweeps are one seed per configuration; the
  fold-to-fold spread is reported but a variance decomposition is not.
- **Association, not causation.** The segmentation-to-severity link is a strong
  association; a targeted intervention would be needed to establish causation.
- **The scraped dataset** inherits any label noise that survived the duplicate
  and support filters.
