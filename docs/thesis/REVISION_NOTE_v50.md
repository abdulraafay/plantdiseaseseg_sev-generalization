# Revision note for v50

This revision corrects the 2026 literature set and the citation integrity issues in v49.

## Reference integrity

- Every one of the 79 cited references now has a matching PDF in `Reference Papers`.
- The unread statistics and software citations were downloaded and checked: Savary et al. (2019), Benjamini and Hochberg (1995), Bland and Altman (1986), Wilcoxon (1945), Harris et al. (2020), Virtanen et al. (2020), Paszke et al. (2019), Pedregosa et al. (2011) and Buslaev et al. (2020).
- The unread **Efron and Tibshirani (1993)** book citation was removed. The bootstrap method is now cited to **Efron (1979)**, the primary paper, which was downloaded and read.
- The archive.org copy of Efron and Tibshirani was access-restricted and showed “Borrow Unavailable”, so it could not be read in full.

## 2026 literature

Added:

- **Chen et al. (2026)**, *Frontiers in Plant Science* 17:1788926. DinoV3 + U-Net for leaf-lesion segmentation on coffee and black gram. Each dataset is split at image level, so it is not a cross-crop holdout.
- **Romero-Benavides et al. (2026)**, *Plant Pathology* 75(3):e70191. SAM3/SAM2/DeepLabV3+ for coffee-rust severity; Dice 0.91 and LCCC 0.95. Single crop.
- **Wu, Q. et al. (2026)**, *The Crop Journal*, in press. AgriMamba: 16-crop, 10,350-image segmentation and severity grading; 93.36% mIoU, 97.20% grading accuracy. Random 8:1:1 split, so not a cross-crop holdout.

Retained as context:

- **Wu, Z. et al. (2026)** and **Cai et al. (2026)**: cross-crop classification, not segmentation.
- **Martinko et al. (2026)**: cross-species leaf segmentation, not disease severity.
- **Yuan et al. (2026)**: severity grading under domain adaptation, not mask-derived continuous severity.
- **Zhang et al. (2026)** and **Wei et al. (2026)**: PlantSeg115 and PlantSeg v7.

Also cited:

- **Thakur et al. (2026)**, *Results in Engineering* 32:112456. Potato-only, PlantVillage, 70/15/15 split; used as an example of a single-crop severity pipeline.

Downloaded but not cited:

- Astani and Hasheminejad (2026), Maheswari et al. (2026) and PlantSegViT (2026) are single-crop severity studies, kept in the library but not used as core evidence.

## Gap statement

Section 2.8 now states that the 2026 segmentation studies either use random image-level splits or a single crop. None holds the recipe fixed across architectures, holds out a whole crop, and measures continuous mask-derived severity against localisation.

## Word count

Chapters 1–6 body: 16,004 words by the paragraph count used for the LJMU profile, four words over the 16,000 guide. A chapter-break fix removed the blank page before Chapter 2; the PDF is now 96 pages.
