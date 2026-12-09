# Revision note for the supervisor

This revision responds to the points in the 7 December 2026 email. No new experiments were run; all new numbers come from the existing run records and analysis artefacts.

## Must fix

1. **Compliance.** Appendix A now reproduces the full research proposal, including its Contents, List of Tables, List of Figures and abbreviations. Appendix B gives the ethics and data-use statement, the PlantSeg v7 Zenodo link and the CC BY-NC 4.0 licence. The declaration is ready for signature; the LJMU exemption reference remains a placeholder pending the School's reference. The AI-use statement is being handled separately.
2. **Resources and reproducibility.** New Appendix C records the L40S GPU, CUDA 13.0, Python 3.11.10, PyTorch 2.14.1, the other library versions, the seed, the optimiser and schedule, and the 88.7 GPU-hours across 111 runs. Section 3.4 now states AdamW with learning rate 6 × 10⁻⁵, weight decay 0.01, 1,500 warm-up iterations and polynomial decay, matching the resolved configurations.
3. **Promised analyses.** Section 5.17 now reports expected calibration error, Brier score and Bland–Altman limits. Section 5.22 reports risk–coverage curves. No promise is left unreported.
4. **Headline comparison.** The abstract, conclusion and Section 5.6 now use the like-for-like paired comparison on the 14 crops scored both ways: Dice 0.755 → 0.656 and R² 0.484 → 0.163, paired drops of 0.098 and 0.321. Table 5.9 adds the paired in-domain row and defines the pooled, paired and cross-crop comparators.
5. **Mechanism.** Section 5.12 now presents severity bias as the exact identity (FP − FN)/N and explains that the +0.962 correlation and 72-of-72 sign agreement are arithmetic checks, not independent evidence. A new table decomposes FP/N and FN/N by severity band; the text reports the crop-level split. The mask-corruption recommendation has been removed from Section 6.4.
6. **RQ4 evidence.** Section 5.22 defines referral precision (detection of the unseen crop, not of the largest errors), defines retained-image MAE, compares entropy with random and oracle referral, and adds a risk–coverage table and a per-crop AUROC table. The 23% figure is the ConvNeXt-B reduction in retained-image MAE at a 50% budget; DeepLabV3+ A0 gives 32%, random gives 0%, and an oracle gives about 75–78%.
7. **Dataset size.** Section 4.2 distinguishes the 7,774-image PlantSeg v7 release used here from the 11,458-image PlantSeg115 variant (Zhang et al. 2026), and explains why v7 was used.
8. **Literature review.** Section 2.1 now documents the databases, search terms, years and inclusion rules. Five 2026 studies are integrated in Sections 2.2–2.5, and the gap in Section 2.8 is narrowed accordingly. The repeated PlantDoc/Barbedo material in Section 2.2 has been consolidated.

## Should fix

- Removed the capacity claim from Section 5.2, the "close to solved" wording from Section 5.4 and the "two patterns" wording from Section 5.10.
- Added the single-seed, no-interval and compute-matched qualifications to the augmentation result, and explained how the A2 rung affects the size of the headline effect.
- Added the oracle (E7) table by crop.
- Added the common-crop comparison to Table 5.2.
- Reported Benjamini–Hochberg adjusted values for the paired tests.
- Trimmed repetition across Sections 5.13, 5.14, 5.16, 5.19 and 5.21, and removed "administrative structure".
- Corrected the LNCS entries to give the proceedings or book title; aligned "Sun and Saenko" and "Müller and Hutter" with the text; added sources for the statistical methods and software; replaced the dataset citation for the yield-loss range with Savary et al. (2019); and checked the CCC attribution to Bock et al. (2020).
- Removed the blank page before the Declaration, kept the Figure 5.5 caption on the same page as the figure, and enlarged its labels.
- Updated the global Contents field, so the PDF no longer shows the placeholder.

## Word count

The chapters 1–6 body is 15,958 words by the paragraph count used for the LJMU profile, under the 16,000 limit.
