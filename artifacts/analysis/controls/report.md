# Cross-crop (LOCO) analysis

Severity is the image-relative disease-pixel-proportion **proxy** (fraction of image pixels that are diseased). The **baseline** predicts the held-out crop's mean severity; it has R² = 0 by construction, so a model with R² < 0 is *worse than guessing that crop's average*. Every number is computed from `eval_test.json` `per_image`; each row is one experiment (one model + one augmentation rung), so folds are never pooled across rungs.

## Aggregate by experiment

| experiment | folds | fg Dice | fg IoU | MAE | R² | bias | R²<0 | worse than baseline |
|---|---|---|---|---|---|---|---|---|
| E10: DeepLabV3+ / R50 [A2] | 6 | 0.532 ± 0.101 | 0.369 ± 0.098 | 0.177 | -1.610 ± 1.560 | +0.070 | 6 | 6 |

## Per-crop — E10: DeepLabV3+ / R50 [A2]

| held-out crop | n | fg Dice | fg IoU | fg P | fg R | MAE | R² | bias | mean GT | mean pred | base MAE | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Potato | 136 | 0.391 | 0.243 | 0.279 | 0.655 | 0.196 | -4.729 | +0.153 | 0.114 | 0.267 | 0.082 | **worse** |
| Tomato | 644 | 0.458 | 0.297 | 0.369 | 0.603 | 0.193 | -2.364 | +0.111 | 0.175 | 0.286 | 0.116 | **worse** |
| Apple | 399 | 0.502 | 0.335 | 0.412 | 0.645 | 0.140 | -1.161 | +0.077 | 0.137 | 0.214 | 0.110 | **worse** |
| Grape | 391 | 0.542 | 0.371 | 0.518 | 0.568 | 0.176 | -0.766 | +0.022 | 0.230 | 0.252 | 0.151 | **worse** |
| Corn | 419 | 0.583 | 0.412 | 0.521 | 0.662 | 0.180 | -0.475 | +0.069 | 0.256 | 0.325 | 0.173 | **worse** |
| Soybean | 469 | 0.713 | 0.554 | 0.724 | 0.702 | 0.177 | -0.163 | -0.012 | 0.382 | 0.370 | 0.201 | **worse** |
