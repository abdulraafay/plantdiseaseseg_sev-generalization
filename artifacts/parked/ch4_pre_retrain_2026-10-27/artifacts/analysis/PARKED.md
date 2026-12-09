# Parked analysis — do not report without confirmation

Nothing here has been deleted. These outputs remain on disk so the work is
reversible, but they are **not reported, cited or reused** in the thesis or the
supervisor materials, and must not be until the author confirms otherwise.

| artifact | produced by | why it is parked |
|---|---|---|
| `rq2_ceiling.csv` | `scripts/21_rq2_severity.py` (`ceiling()`) | label-noise "ceiling" |
| `rq2_ceiling.png` / `.pdf` | `scripts/21_rq2_severity.py` | label-noise "ceiling" |
| `proxy_noise_floor.csv` | `scripts/23_proxy_validity.py` | label-noise "ceiling" |

## Why the label-noise ceiling is parked

The "ceiling" was meant to bound how well any model could agree with the severity
labels, by measuring how much the annotation disagrees with itself on
near-duplicate images.

Two problems:

1. **The evidence was never seen by the model.** The near-duplicate clusters live
   in the *raw* scraped manifest (7,774 rows). They are removed before any
   training or testing — verified: zero duplicate images appear in any split. So
   a figure derived from them cannot bound a model R², because the model was
   never evaluated on that data.

2. **The helper mixes two populations.** In `scripts/21_rq2_severity.py`,
   `ceiling()` takes the noise term from the full manifest but the total-variance
   term from the evaluated records — two different sets in one ratio. It happens
   to land near the manifest-only value (0.8415 vs 0.8408) only because the two
   variances are almost identical (0.0445 vs 0.0443). That is coincidence, not
   method.

For both reasons the ceiling, and any "fraction of ceiling" figure built on it,
are excluded from the reported results. The severity R² figures that *are*
reported all come from real model evaluations (`eval_test.json`, `per_fold.csv`,
`rq2_severity.csv`, `rq3_paired_deltas.csv`).

Unparking this requires fixing `ceiling()` to draw both terms from the same
population, and re-deriving the model-side comparison from scratch.
