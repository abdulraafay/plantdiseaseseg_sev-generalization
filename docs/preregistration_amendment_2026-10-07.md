# Pre-registration amendment — LDO fold selection (7 October 2026)

## What changes

The **leave-disease-out (E8) fold set** is redefined. The original set was
crop-matched: the 6 LOCO-subset crops × 2 diseases each (12 folds). It is
replaced by a **stratified pilot of 21 folds**, selected on training-set size.

The rule below is fixed *before* any of the new folds are run, and the remaining
37 folds are deferred pending a review of the trend.

## Selection rule

1. Take the 58 disease classes that have an LDO split.
2. Rank them by **training-set size** (`n_train`, the number of training images
   of that disease in the standard split).
3. Select the **7 lowest**, the **7 closest to the median**, and the **7
   highest** — 21 folds.

Training-set size is a property of the dataset, fixed before any model was
trained. It therefore **cannot leak test information into the selection**, unlike
selecting on in-domain R², whose test images overlap the LDO test set for the
same disease.

## The 21 folds

**Rarest 7** (`n_train` 34–39)

| fold | n_train | n_test |
|---|---|---|
| Ginger::ginger sheath blight | 34 | 11 |
| Lettuce::lettuce downy mildew | 35 | 13 |
| Rice::rice blast | 36 | 11 |
| Zucchini::zucchini bacterial wilt | 36 | 11 |
| Peach::peach scab | 37 | 10 |
| Maple::maple tar spot | 39 | 11 |
| Zucchini::zucchini yellow mosaic virus | 39 | 11 |

**Median 7** (`n_train` 55–63; dataset median 59)

| fold | n_train | n_test |
|---|---|---|
| Wheat::wheat stem rust | 55 | 18 |
| Garlic::garlic leaf blight | 57 | 13 |
| Cabbage::cabbage black rot | 59 | 18 |
| Grape::grape black rot | 59 | 18 |
| Soybean::soybean mosaic | 61 | 17 |
| Tomato::tomato septoria leaf spot | 62 | 18 |
| Peach::peach brown rot | 63 | 19 |

**Highest 7** (`n_train` 104–224)

| fold | n_train | n_test |
|---|---|---|
| Cucumber::cucumber powdery mildew | 104 | 27 |
| Apple::apple scab | 113 | 35 |
| Wheat::wheat powdery mildew | 117 | 34 |
| Grape::grape downy mildew | 147 | 41 |
| Wheat::wheat head scab | 149 | 32 |
| Wheat::wheat stripe rust | 153 | 37 |
| Citrus::citrus canker | 224 | 64 |

Two of these (Grape::grape black rot, Apple::apple scab) are already trained, so
**19 new runs** are required. The pilot spans **15 crops**, against 6 for the old
crop-matched set.

## What is deferred

The other **37 folds** stay in the plan, marked `pending`. After the pilot is
reviewed we decide whether to extend to the full 58.

## Why three bands

Two bands (rarest / highest) would show a contrast but not whether the
relationship is **monotone**. Three bands let the severity cost of an unseen
disease be read as a trend: if the middle band sits between the other two, the
effect is monotone in data size; if it does not, the effect is not a simple
function of data size.

## Decision (8 October 2026) — complete the full sweep

The pilot's trend was reviewed on 19 of 21 folds and the decision was to **run
all 58 classes**. Reasoning:

- The pilot showed a **non-monotone** pattern (rarest −0.78, median +0.15,
  highest −0.88), which is *not* a data-size effect: the highest band contains
  two Wheat diseases, both strongly negative, and Wheat is a known-hard crop
  from the crop-shift experiment. Removing Wheat lifts that band to +0.19.
- A stratified sample cannot support an unbiased average, and the headline
  comparison against crop-shift needs one.
- Crop identity confounds the data-size bands, and only the full sweep can
  separate them.

The 37 remaining folds therefore move from `pending` to `ready` (full tier).
Status at the decision point: 8 folds done before the pilot, 19 added by the
pilot, **31 remaining**.

**Correction.** The `n_test` column above used the *standard split's* test
counts. The LDO test set is actually **all images of the held-out disease**
(50–209), not the standard-split subset (10–64). The selection rule is
unaffected; only the description was wrong.

## What this sample can and cannot support

- **Can**: a statement about the *trend* of disease-shift severity cost across the
  data-size range, and a bounded range ("between X and Y across the rarest and
  commonest diseases").
- **Cannot**: an unbiased estimate of the *average* disease-shift effect, because
  the sample is deliberately stratified rather than random. The headline
  comparison against crop-shift (R² ≈ 0.13) must not be made from this sample
  alone. If a representative number is needed, it requires the full 58 or a
  separate pre-registered random sample.

## Review criterion

Once the 21 folds are scored, plot the held-out severity R² and foreground Dice
against `n_train`, with the three bands marked, and compare against:

- the crop-shift reference (E5, R² ≈ 0.13), and
- the in-domain reference (E2, R² ≈ 0.65).

Then decide: extend to the full 58, extend to one band, or stop.
