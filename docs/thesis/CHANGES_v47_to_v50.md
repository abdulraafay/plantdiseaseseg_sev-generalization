# Changes from v47 to v50

> **Note:** v50 has been superseded by v51. The six corrections and the repetition
> reduction applied after v50 are recorded in `CHANGES_v50_to_v51.md`. The
> `v51_vs_v47_REVIEW` copy contains every change since the submitted version.

`v47` is the version submitted to the supervisor. `v50` is the current revision. The marked-up copy is `LJMU_MSc_Thesis_v50_vs_v47_REVIEW.docx` / `.pdf`.

## Highlight key

- **Yellow**: changed or added body text, tables or figure caption.
- **Turquoise**: new or corrected reference entry.
- **Green**: new or replaced appendix content.

## Must fix

| Area | Pages in v50 | What changed |
|---|---:|---|
| Compliance | 79–94 | Appendix A now contains the full research proposal, including its own Contents, List of Tables, List of Figures and abbreviations. |
| Ethics and licence | 95 | Appendix B replaced with the ethics/data-use statement, PlantSeg v7 DOI, licence and figure attribution. |
| Environment | 96 | Appendix C added: L40S, CUDA 13.0, PyTorch 2.14.1, Python 3.11.10, library versions, seed, AdamW, 6 × 10⁻⁵, weight decay 0.01, 1,500 warm-up, polynomial decay, 88.7 GPU-hours. |
| Reproducibility | 31 | §3.4 corrected from SGD + cosine to AdamW + polynomial. |
| Promised analyses | 59–66 | ECE, Brier and Bland–Altman in §5.17; risk–coverage in §5.22. |
| Headline comparison | 4, 43, 56, 69 | Abstract, §5.6, Table 5.9 and conclusion now use the paired comparison: Dice 0.755 → 0.656, R² 0.484 → 0.163, drops 0.098 and 0.321. |
| Mechanism | 50–52 | §5.12 now gives the exact identity (FP − FN)/N; Table 5.5 decomposes FP/FN by severity band; crop-level split added. The mask-corruption recommendation was removed from §6.4. |
| RQ4 | 64–66 | §5.22 defines referral precision and retained-image MAE, compares random and oracle referral, and adds Tables 5.13 and 5.14. |
| Dataset | 37 | §4.2 distinguishes PlantSeg v7 (7,774 images) from PlantSeg115 (11,458) and justifies v7. |
| Literature search | 18 | §2.1 adds databases, terms, years and inclusion rules. |
| 2026 literature | 18–28 | Chen et al. (2026), Romero-Benavides et al. (2026), AgriMamba (Wu, Q. et al. 2026), Thakur et al. (2026), plus Wu Z., Cai, Martinko, Yuan, Zhang and Wei. |
| Gap statement | 28 | §2.8 now states that the 2026 studies either use random image-level splits or a single crop, so none isolates an unseen crop. |

## Should fix

| Area | Pages in v50 | What changed |
|---|---:|---|
| Overstatements | 41, 49 | §5.2 capacity claim corrected; §5.3 no longer says severity follows capacity; §5.4 “close to solved” removed; §5.10 “two patterns” replaced. |
| Augmentation caveat | 54, 64 | Single-seed, no-interval and A2-rung caveats added; §5.21 rewritten as an effect-size note. |
| Oracle table | 54 | Table 5.7 added, oracle control by crop. |
| Table 5.2 | 44 | Common-crop comparison added; different crop sets no longer compared directly. |
| Benjamini–Hochberg | 56 | Adjusted q-values reported for the paired tests. |
| Repetition and filler | 18–28, 62–67 | Trimmed; “administrative structure” removed. |
| References | 72–78 | LNCS entries corrected; Sun and Saenko / Müller and Hutter aligned; statistical and software sources added; Savary et al. used for the yield-loss range; Bock CCC attribution checked. |
| Layout | 2–12, 44, 96 | Dedication page removed; no blank pages; Figure 5.5 caption kept with the figure; labels enlarged; global Contents field updated. |

## Corrections made after the reference audit

- **Mohanty et al. (2016)**: removed the field-image drop attribution; PlantDoc (Singh et al. 2020) carries that claim.
- **§2.5**: Mohanty/Singh no longer cited for a cross-crop drop; Singh covers controlled-to-field, Wu Z. and Cai cover cross-crop classification.
- **Bock et al. (2020)**: “disagree substantially” changed to “bias and variability.”
- **Fuentes et al. (2017)**: “field capture” changed to “robust detection.”
- **Wang et al. (2017)**: “ordinal stages” changed to “four stages.”
- **Efron and Tibshirani (1993)** removed as unread; bootstrap now cites **Efron (1979)**.

## Deletions not visible as highlights

- The Dedication page was removed.
- The old short Appendix A and old Appendix B were replaced by the full proposal, the ethics statement and Appendix C.
- Removed sentences include “administrative structure,” “close to solved,” “Two patterns,” “A single localisation score would hide…,” the old association wording, and the mask-corruption future recommendation.
- Table numbers were renumbered after the new tables were inserted.

## Build

- 96 pages, no blank pages.
- Body 16,004 words.
- 311/311 numeric checks pass.
- Contents field updated.
- Appendix A p. 79; Appendix B p. 95; Appendix C p. 96.
