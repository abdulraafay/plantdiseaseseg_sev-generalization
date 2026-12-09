# Leave-disease-out (E8) analysis

Severity is the image-relative disease-pixel-proportion **proxy**. Each fold holds out one disease (58 total) while keeping its crop in training, so this isolates **disease shift** from the crop shift tested by E5/E6. We lead with **foreground Dice** (disease vs background); the held-out class has no training pixels, so per-class mIoU is 0 by construction and is not reported. The **baseline** predicts the held-out disease's mean severity; R² < 0 means *worse than guessing that disease's average*.

## Aggregate (unbiased average over 58 held-out diseases)

| metric | value |
|---|---|
| folds (diseases) | 58 |
| fg Dice | **0.639** ± 0.144  (95% CI 0.601–0.674) |
| fg IoU | 0.485 |
| severity MAE | 0.099 |
| severity R² | **-0.058** ± 0.950  (95% CI -0.324–+0.167) |
| severity bias | -0.030 |
| folds with R² < 0 | 20 / 58 |
| crop-weighted fg Dice | 0.640 |

## Disease shift (E8) vs crop shift (E5/E6) vs in-domain (E2)

| condition | folds | fg Dice | severity R² |
|---|---|---|---|
| **disease shift (E8)** | 58 | 0.639 | -0.058 |
| in-domain (DeepLabV3+/R50) | 1 | 0.771 | +0.648 |
| crop-shift (DeepLabV3+/R50, 14) | 14 | 0.654 | +0.128 |
| crop-shift (ConvNeXt-B, 9) | 9 | 0.714 | +0.347 |

## Per crop (mean over the crop's held-out diseases)

| crop | diseases | fg Dice | MAE | R² | bias | R²<0 |
|---|---|---|---|---|---|---|
| Ginger | 1 | 0.381 ± 0.000 | 0.063 | -1.039 ± 0.000 | +0.042 | 1 |
| Banana | 2 | 0.434 ± 0.266 | 0.140 | -0.486 ± 0.513 | -0.120 | 1 |
| Maple | 1 | 0.472 ± 0.000 | 0.099 | -3.985 ± 0.000 | +0.046 | 1 |
| Citrus | 2 | 0.530 ± 0.134 | 0.063 | +0.050 ± 0.417 | -0.020 | 1 |
| Zucchini | 3 | 0.568 ± 0.119 | 0.211 | -0.731 ± 0.295 | -0.021 | 3 |
| Garlic | 2 | 0.591 ± 0.104 | 0.063 | -0.168 ± 0.232 | +0.015 | 1 |
| Wheat | 8 | 0.591 ± 0.167 | 0.104 | -0.519 ± 1.504 | -0.052 | 4 |
| Cabbage | 1 | 0.596 ± 0.000 | 0.058 | -0.557 ± 0.000 | +0.014 | 1 |
| Apple | 4 | 0.630 ± 0.042 | 0.081 | +0.147 ± 0.307 | -0.025 | 2 |
| Tomato | 6 | 0.638 ± 0.061 | 0.084 | +0.079 ± 0.764 | -0.025 | 1 |
| Peach | 3 | 0.659 ± 0.159 | 0.073 | +0.317 ± 0.508 | -0.057 | 1 |
| Cucumber | 3 | 0.659 ± 0.165 | 0.146 | +0.132 ± 0.261 | +0.033 | 2 |
| Grape | 3 | 0.667 ± 0.013 | 0.095 | +0.248 ± 0.036 | -0.032 | 0 |
| Rice | 1 | 0.675 ± 0.000 | 0.024 | +0.610 ± 0.000 | +0.018 | 0 |
| Bell pepper | 1 | 0.682 ± 0.000 | 0.038 | +0.397 ± 0.000 | -0.012 | 0 |
| Lettuce | 1 | 0.683 ± 0.000 | 0.165 | +0.127 ± 0.000 | -0.087 | 0 |
| Coffee | 2 | 0.683 ± 0.038 | 0.045 | +0.507 ± 0.182 | -0.025 | 0 |
| Cherry | 1 | 0.691 ± 0.000 | 0.050 | +0.779 ± 0.000 | +0.035 | 0 |
| Corn | 4 | 0.704 ± 0.095 | 0.084 | +0.392 ± 0.216 | -0.026 | 0 |
| Potato | 2 | 0.718 ± 0.064 | 0.049 | +0.445 ± 0.367 | +0.015 | 0 |
| Soybean | 5 | 0.738 ± 0.113 | 0.143 | +0.068 ± 0.683 | -0.100 | 1 |
| Squash | 1 | 0.838 ± 0.000 | 0.122 | +0.203 ± 0.000 | -0.042 | 0 |
| Bean | 1 | 0.892 ± 0.000 | 0.093 | +0.711 ± 0.000 | -0.007 | 0 |

## Per disease (sorted by fg Dice)

| crop | disease | n | fg Dice | fg P | fg R | MAE | R² | bias | vs baseline |
|---|---|---|---|---|---|---|---|---|---|
| Banana | banana bunchy top | 73 | 0.168 | 0.273 | 0.121 | 0.082 | -0.999 | -0.062 | **worse** |
| Wheat | wheat powdery mildew | 175 | 0.336 | 0.881 | 0.207 | 0.279 | -0.725 | -0.275 | **worse** |
| Wheat | wheat head scab | 202 | 0.357 | 0.339 | 0.378 | 0.126 | -4.230 | +0.013 | **worse** |
| Ginger | ginger sheath blight | 53 | 0.381 | 0.299 | 0.526 | 0.063 | -1.039 | +0.042 | **worse** |
| Citrus | citrus greening disease | 93 | 0.396 | 0.456 | 0.349 | 0.087 | -0.367 | -0.028 | **worse** |
| Cucumber | cucumber bacterial wilt | 80 | 0.426 | 0.546 | 0.349 | 0.146 | -0.014 | -0.079 | **worse** |
| Peach | peach leaf curl | 121 | 0.435 | 0.844 | 0.293 | 0.106 | -0.401 | -0.105 | **worse** |
| Zucchini | zucchini yellow mosaic virus | 56 | 0.468 | 0.777 | 0.335 | 0.252 | -0.801 | -0.224 | **worse** |
| Maple | maple tar spot | 57 | 0.472 | 0.397 | 0.583 | 0.099 | -3.985 | +0.046 | **worse** |
| Garlic | garlic leaf blight | 78 | 0.486 | 0.546 | 0.438 | 0.056 | -0.400 | -0.017 | **worse** |
| Zucchini | zucchini bacterial wilt | 54 | 0.500 | 0.522 | 0.480 | 0.165 | -1.053 | -0.021 | **worse** |
| Wheat | wheat loose smut | 129 | 0.501 | 0.557 | 0.454 | 0.069 | -0.963 | -0.018 | **worse** |
| Tomato | tomato yellow leaf curl virus | 60 | 0.514 | 0.523 | 0.505 | 0.131 | -1.614 | -0.008 | **worse** |
| Apple | apple black rot | 62 | 0.561 | 0.726 | 0.457 | 0.094 | -0.191 | -0.059 | **worse** |
| Soybean | soybean downy mildew | 71 | 0.563 | 0.941 | 0.402 | 0.252 | -1.263 | -0.248 | **worse** |
| Corn | corn smut | 131 | 0.588 | 0.737 | 0.489 | 0.092 | +0.128 | -0.074 | better |
| Cabbage | cabbage black rot | 88 | 0.596 | 0.563 | 0.633 | 0.058 | -0.557 | +0.014 | **worse** |
| Wheat | wheat bacterial leaf streak (black chaff) | 80 | 0.598 | 0.748 | 0.498 | 0.101 | -0.052 | -0.063 | **worse** |
| Tomato | tomato leaf mold | 102 | 0.631 | 0.756 | 0.542 | 0.068 | +0.235 | -0.045 | better |
| Apple | apple scab | 166 | 0.633 | 0.573 | 0.708 | 0.055 | +0.443 | +0.022 | better |
| Tomato | tomato bacterial leaf spot | 87 | 0.640 | 0.698 | 0.591 | 0.100 | +0.329 | -0.034 | better |
| Coffee | coffee berry blotch | 64 | 0.645 | 0.608 | 0.688 | 0.020 | +0.325 | +0.007 | better |
| Corn | corn northern leaf blight | 92 | 0.650 | 0.582 | 0.736 | 0.055 | +0.239 | +0.029 | better |
| Grape | grape downy mildew | 209 | 0.654 | 0.796 | 0.555 | 0.105 | +0.220 | -0.067 | better |
| Potato | potato early blight | 60 | 0.655 | 0.601 | 0.719 | 0.070 | +0.079 | +0.026 | better |
| Wheat | wheat stem rust | 84 | 0.655 | 0.695 | 0.620 | 0.080 | +0.448 | -0.019 | better |
| Tomato | tomato late blight | 117 | 0.657 | 0.776 | 0.569 | 0.058 | +0.519 | -0.040 | better |
| Apple | apple rust | 98 | 0.659 | 0.749 | 0.588 | 0.065 | +0.464 | -0.028 | better |
| Grape | grape black rot | 87 | 0.662 | 0.603 | 0.734 | 0.059 | +0.227 | +0.028 | better |
| Citrus | citrus canker | 321 | 0.664 | 0.721 | 0.616 | 0.039 | +0.467 | -0.013 | better |
| Apple | apple mosaic virus | 73 | 0.666 | 0.734 | 0.609 | 0.108 | -0.126 | -0.038 | **worse** |
| Soybean | soybean frog eye leaf spot | 140 | 0.666 | 0.874 | 0.538 | 0.148 | +0.251 | -0.122 | better |
| Rice | rice blast | 50 | 0.675 | 0.591 | 0.789 | 0.024 | +0.610 | +0.018 | better |
| Bell pepper | bell pepper blossom end rot | 80 | 0.682 | 0.733 | 0.638 | 0.038 | +0.397 | -0.012 | better |
| Lettuce | lettuce downy mildew | 53 | 0.683 | 0.784 | 0.606 | 0.165 | +0.127 | -0.087 | better |
| Tomato | tomato early blight | 145 | 0.684 | 0.634 | 0.742 | 0.043 | +0.537 | +0.018 | better |
| Grape | grape leaf spot | 63 | 0.684 | 0.778 | 0.611 | 0.122 | +0.299 | -0.058 | better |
| Cherry | cherry leaf spot | 66 | 0.691 | 0.607 | 0.801 | 0.050 | +0.779 | +0.035 | better |
| Garlic | garlic rust | 80 | 0.695 | 0.602 | 0.823 | 0.071 | +0.063 | +0.047 | better |
| Banana | banana black leaf streak | 110 | 0.701 | 0.910 | 0.570 | 0.199 | +0.027 | -0.177 | better |
| Wheat | wheat stripe rust | 212 | 0.702 | 0.639 | 0.778 | 0.061 | +0.270 | +0.028 | better |
| Tomato | tomato septoria leaf spot | 92 | 0.704 | 0.767 | 0.650 | 0.102 | +0.469 | -0.041 | better |
| Coffee | coffee leaf rust | 107 | 0.721 | 0.868 | 0.617 | 0.070 | +0.689 | -0.057 | better |
| Zucchini | zucchini powdery mildew | 124 | 0.736 | 0.612 | 0.921 | 0.217 | -0.340 | +0.181 | **worse** |
| Corn | corn gray leaf spot | 76 | 0.736 | 0.853 | 0.648 | 0.088 | +0.541 | -0.064 | better |
| Peach | peach scab | 53 | 0.748 | 0.798 | 0.704 | 0.052 | +0.688 | -0.023 | better |
| Soybean | soybean mosaic | 88 | 0.768 | 0.896 | 0.672 | 0.105 | +0.226 | -0.087 | better |
| Wheat | wheat septoria blotch | 126 | 0.771 | 0.852 | 0.704 | 0.055 | +0.471 | -0.035 | better |
| Cucumber | cucumber powdery mildew | 144 | 0.774 | 0.660 | 0.935 | 0.168 | -0.088 | +0.148 | **worse** |
| Cucumber | cucumber angular leaf spot | 148 | 0.777 | 0.748 | 0.809 | 0.124 | +0.499 | +0.032 | better |
| Potato | potato late blight | 76 | 0.782 | 0.763 | 0.802 | 0.027 | +0.812 | +0.005 | better |
| Peach | peach brown rot | 90 | 0.793 | 0.886 | 0.717 | 0.062 | +0.664 | -0.042 | better |
| Soybean | soybean bacterial blight | 59 | 0.806 | 0.803 | 0.809 | 0.115 | +0.475 | +0.003 | better |
| Wheat | wheat leaf rust | 72 | 0.808 | 0.895 | 0.737 | 0.062 | +0.629 | -0.046 | better |
| Squash | squash powdery mildew | 136 | 0.838 | 0.873 | 0.806 | 0.122 | +0.203 | -0.042 | better |
| Corn | corn rust | 120 | 0.841 | 0.835 | 0.847 | 0.101 | +0.660 | +0.006 | better |
| Soybean | soybean rust | 63 | 0.887 | 0.926 | 0.851 | 0.096 | +0.652 | -0.046 | better |
| Bean | bean rust | 72 | 0.892 | 0.898 | 0.886 | 0.093 | +0.711 | -0.007 | better |
