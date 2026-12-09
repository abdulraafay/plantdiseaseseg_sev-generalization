# Reference version audit — v52

Checked all 80 entries in `references.md` against Crossref and OpenAlex metadata,
using the preference order **journal article > conference proceedings > preprint**.
The test was whether a later journal or proceedings version of the same work
exists. Four entries had one and were updated. Five remain preprint-only because
no later version exists.

## Updated to the journal version of record

| Entry | Superseded version | Version now cited |
|---|---|---|
| Chen, J. et al. (TransUNet) | arXiv:2102.04306 (2021) | *Medical Image Analysis*, 97, article 103280 (2024). doi:10.1016/j.media.2024.103280 |
| Goodfellow, I. et al. (GANs) | NIPS 2014 | *Communications of the ACM*, 63(11), pp. 139–144 (2020). doi:10.1145/3422622 |
| Lin, T. et al. (focal loss) | ICCV 2017 | *IEEE TPAMI*, 42(2), pp. 318–327 (2020). doi:10.1109/TPAMI.2018.2858826 |
| Long, J. et al. (fully convolutional network) | CVPR 2015 | *IEEE TPAMI*, 39(4), pp. 640–651 (2017). doi:10.1109/TPAMI.2016.2572683 |

In-text citations were changed to Chen et al. (2024), Goodfellow et al. (2020),
Lin et al. (2020) and Long et al. (2017). These are bibliographic updates, not new
claims: each method attribution was already checked against the full text of the
earlier version, and the journal versions describe the same work.

## Preprint-only entries retained

These have no later journal or proceedings version of the same work. The arXiv
version is therefore the version of record available.

| Entry | Status |
|---|---|
| Arjovsky, M. et al. (2019) Invariant Risk Minimization | arXiv only; no later version found. |
| Beyer, L. et al. (2020) Are we done with ImageNet? | arXiv only; no later version found. |
| Chen, L. et al. (2017) Rethinking Atrous Convolution (DeepLabV3) | Technical report / arXiv only; the later DeepLabV3+ paper is a different work. |
| DeVries, T. and Taylor, G. W. (2017) Cutout | arXiv only; no later version found. |
| Hughes, D. P. and Salathé, M. (2015) PlantVillage repository | arXiv only; the 2016 Frontiers paper by Mohanty et al. is a separate study. |

## Software citations

All software cited in §3.9 is referenced to a journal or conference paper, not a
preprint or package documentation.

| Software | Citation | Type |
|---|---|---|
| PyTorch | Paszke et al. (2019) | NeurIPS proceedings |
| NumPy | Harris et al. (2020) | *Nature* |
| SciPy | Virtanen et al. (2020) | *Nature Methods* |
| scikit-learn | Pedregosa et al. (2011) | *Journal of Machine Learning Research* |
| Albumentations | Buslaev et al. (2020) | *Information* |

Appendix C lists the resolved package versions, including `torchvision`, `pandas`
and `timm`. These are environment records rather than cited claims; the software
paragraph in §3.9 cites the five libraries whose behaviour the method depends on.

## Result

- 80 references in the list.
- 4 updated from a conference paper or preprint to a journal version.
- 5 remain preprint-only, each with no later version of the same work.
- 5 software citations, all versions of record.
- No remaining entry cites a superseded version where a journal or proceedings
  version exists.
