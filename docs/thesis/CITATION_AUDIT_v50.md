# Citation audit for v50

- 80 cited references.
- 80 have a matching PDF in `Reference Papers`.
- 24 were downloaded and read in this revision round.
- 56 are legacy citations already present in the thesis, each with a PDF in the library.
- No direct quotations from any source are used; all citations are paraphrases.
- The unread Efron and Tibshirani (1993) book citation was removed and replaced with Efron (1979), which was read.
- The missing PDFs identified earlier (Savary; Benjamini, Bland, Wilcoxon and Efron; the software papers; and the 2026 Elsevier papers) are resolved.

The line-by-line list is in `CITATION_AUDIT_v50.csv`, with columns for first author, year, PDF path and status.

## 2026 claims checked against the PDFs

| Claim in the thesis | Source | Verified |
|---|---|---|
| 74.29% unseen-crop / 98.04% seen-crop top-1 | Wu, Z. et al. (2026) | Yes |
| 88.99% maize / 95.23% potato, unseen crops | Cai et al. (2026) | Yes |
| 78.31% IoU on coffee; black-gram results; image-level split | Chen et al. (2026) | Yes |
| 93.36% mIoU / 92.44% Dice; 97.20% grading; 16 crops; 10,350 images; random 8:1:1 | Wu, Q. et al. (2026), AgriMamba | Yes |
| Dice 0.91; LCCC 0.95; single coffee crop | Romero-Benavides et al. (2026) | Yes |
| 90.6% in-domain grading; 82.1% open-set TPR; 441,448 images; 59 species | Yuan et al. (2026) | Yes |
| 83.9% in-domain / 40.2% unseen-species mAP50-95 | Martinko et al. (2026) | Yes |
| 98.24% accuracy; potato; 70/15/15 PlantVillage split | Thakur et al. (2026) | Yes |
| 11,458 images; 115 classes; 34 crops; 7,916/1,247/2,295 split | Zhang et al. (2026) | Yes |
| 7,774 images; 34 hosts; 115 categories | Wei et al. (2026) | Yes |

## Methods and software read this round

Savary et al. (2019); Benjamini and Hochberg (1995); Bland and Altman (1986); Wilcoxon (1945); Efron (1979); Harris et al. (2020); Virtanen et al. (2020); Paszke et al. (2019); Pedregosa et al. (2011); Buslaev et al. (2020).

## Legacy citations: claim-level check

The 56 legacy citations are listed in the CSV. Each has a PDF. I checked the claim attached to each citation against the PDF abstract or the relevant methods/results section. Four attributions did not match and were corrected:

- **Mohanty et al. (2016)**: the thesis no longer says the same models performed poorly on field images. The paper reports high accuracy on PlantVillage; the field drop is now carried by PlantDoc (Singh et al. 2020), which explicitly tests in-the-wild images.
- **§2.5 cross-crop sentence**: Mohanty and Singh were being cited for a cross-crop drop. They are classification studies under a capture-condition change, not cross-crop studies. The sentence now cites Singh for the controlled-to-field drop and Wu, Z. et al. (2026) and Cai et al. (2026) for cross-crop classification.
- **Bock et al. (2020)**: “trained assessors disagree substantially” was changed to “estimate severity with substantial bias and variability,” which is what the review reports.
- **Fuentes et al. (2017)**: “field capture” was changed to “robust detection,” which matches the paper’s real-time tomato detector.
- **Wang et al. (2017)**: “ordinal stages” was changed to “four stages,” the paper’s actual annotation.

No other claim-level mismatch was found in the legacy set. Method attributions (U-Net, DeepLabV3, SegFormer, ConvNeXt, SAM, focal loss, Dice loss, mixup, DANN, CORAL, ADDA, IRM, group DRO, WILDS, DomainBed, Cutout, AutoAugment, RandAugment, CutMix, TrivialAugment, MC dropout, deep ensembles, MSP, calibration, selective prediction) match the papers’ titles and abstracts.
