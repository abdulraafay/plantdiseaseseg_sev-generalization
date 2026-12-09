# Review guide for v49

The clean submission file is `LJMU_MSc_Thesis_v49.docx` / `.pdf`. The marked-up copy is `LJMU_MSc_Thesis_v49_REVIEW.docx` / `.pdf`.

Highlight key in the review copy:

- **Yellow** — substantive change: numbers, claims, new analysis, new appendix.
- **Turquoise** — literature, search strategy, references or dataset link.
- **Green** — front matter, table caption or new table marker.

Minor prose trims are either yellow or listed at the end.

## Yellow: check these first

| Page | Section | What to check |
|---:|---|---|
| 4 | Abstract | Paired headline: Dice 0.755 → 0.656, R² 0.484 → 0.163, drops 0.098 and 0.321. Exactly 250 words. |
| 13 | 1.1 | Yield-loss range changed to 10–40% with Savary et al. (2019). |
| 31 | 3.4 | AdamW, 6 × 10⁻⁵, weight decay 0.01, 1,500 warm-up, polynomial decay. |
| 33 | 3.7 | Shortened metric definitions; no change to the metrics themselves. |
| 35 | 3.9 | Bootstrap, Wilcoxon and BH citations; software paragraph; Bland–Altman/ECE/Brier now reported in §5.17. |
| 41 | 5.2–5.4 | Capacity overstatement removed; “close to solved” replaced; severity ordering no longer claimed as capacity-monotone. |
| 43 | 5.6 | Like-for-like paired comparison and the three comparators. |
| 47 | 5.9 | Shorter second Zucchini illustration. |
| 49 | 5.10 | “Two patterns” replaced by “Each crop failed for a different reason”; shorter Zucchini bullet. |
| 50–52 | 5.12 | Exact identity (FP − FN)/N; Table 5.5 by severity band; crop-level FP/FN discussion. |
| 54 | 5.13 | Single-seed, no-interval and A2-rung caveats. |
| 54 | 5.14 | New Table 5.7, oracle control by crop. |
| 56 | 5.16 | New paired row in Table 5.9; BH-adjusted q-values. |
| 59 | 5.17 | ECE, Brier and Bland–Altman limits; Bock CCC wording. |
| 62–64 | 5.18–5.21 | Paired R² 0.48 → 0.16; compression wording; trimmed mechanism repetition; new §5.21. |
| 64–66 | 5.22 | RQ4 definitions, random/oracle comparison, Tables 5.13 and 5.14. |
| 66 | 5.23 | New limitations on the arithmetic decomposition and referral precision. |
| 67 | 5.24 | Summary now uses the paired R² and the exact decomposition. |
| 69–71 | 6.2–6.4 | Paired conclusion numbers; RQ4 wording; contribution 4; mask-corruption recommendation removed. |
| 96 | Appendix C | Hardware, software, seed, optimiser, schedule and 88.7 GPU-hours. |

## Turquoise: literature and references

| Page | Section | What to check |
|---:|---|---|
| 18 | 2.1 | Documented search strategy: databases, terms, years, inclusion rules. |
| 18–20 | 2.2 | Shortened opening; PlantDoc/Barbedo repetition consolidated; label-quality paragraph trimmed. |
| 20–21 | 2.3 | Ordinal, split and evaluation paragraphs trimmed. |
| 21–23 | 2.4 | Architecture synthesis shortened; loss-function paragraph removed. |
| 23–26 | 2.5 | Sun and Saenko; Müller and Hutter; shortened augmentation limits. |
| 26–27 | 2.6 | Near-duplication wording and final paragraph tightened. |
| 27 | 2.7 | Risk–coverage framework paragraph shortened. |
| 72–78 | References | New/fixed entries: Savary, Benjamini–Hochberg, Bland–Altman, Efron–Tibshirani, Wilcoxon, PyTorch, NumPy, SciPy, scikit-learn, Albumentations; corrected Ronneberger, Chen 2018, Sudre and Sun/Saenko entries. |
| 95 | Appendix B | Full Zenodo URL. |

## Green: front matter and tables

- Page 3: supervisor’s full name, Dr Gunjan Chhabra.
- Table captions and new/changed tables: 5.5, 5.7, 5.9, 5.13, 5.14 and C.1.
- Dedication page removed. There are no blank pages.
- Global Contents field updated; no “Right-click here” placeholder.

## Minor prose trims not central to the argument

Pages 17 (§1.7), 37 (§4.1), 37 (§4.3.1), 39 (§4.4.1), 63 (§5.19), 66 (§5.23) and 69 (§6.1) contain shorter wording only. They do not change a number or a claim.
