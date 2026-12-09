# Changes from v51 to v52

`v52` is the sign-and-send build. It applies the reference-version audit and the
font correction.

## Font correction

The only non-approved font in v51 was **Consolas**, used for inline code tokens.
It appeared in the literature-search terms, `ce_dice`, the Bing filename,
`images`, the formula parameters `v`, `u` and `r`, and the Appendix C paths.
LJMU permits Times New Roman or Arial, so inline tokens now use **Times New
Roman**; single-letter variables are italic.

- Keywords were already Times New Roman 12 pt and are unchanged.
- Formula parameters (`N`, `FP`, `FN`, `v`, `u`, `r`) are now Times New Roman
  italic.
- The PDF font list no longer contains Consolas. Remaining fonts are Times New
  Roman variants, Arial spaces in list indents, and the standard Symbol list
  bullet.

## Reference-version audit

Four entries had a later journal version of the same work and were updated:

- Chen, J. et al. (2024), TransUNet, *Medical Image Analysis* 97:103280.
- Goodfellow, I. et al. (2020), GANs, *Communications of the ACM* 63(11):139–144.
- Lin, T. et al. (2020), focal loss, *IEEE TPAMI* 42(2):318–327.
- Long, J. et al. (2017), fully convolutional network, *IEEE TPAMI* 39(4):640–651.

In-text citations were updated to match. Five entries remain preprint-only
because no later version exists: Arjovsky et al. (2019), Beyer et al. (2020),
Chen, L. et al. (2017), DeVries and Taylor (2017), and Hughes and Salathé (2015).
The software citations were checked: PyTorch (NeurIPS 2019), NumPy (*Nature*
2020), SciPy (*Nature Methods* 2020), scikit-learn (JMLR 2011) and Albumentations
(*Information* 2020) are all versions of record. The full audit is in
`REFERENCE_VERSION_AUDIT_v52.md`.

## Build

- 95 pages, no blank pages, Contents field updated.
- 324/324 checks pass.
- Appendix A p. 78; Appendix B p. 94; Appendix C p. 95.
- Body prose unchanged at about 14,530 words.
- `LJMU_MSc_Thesis_v52.docx` is the editable sign copy; the PDF is the send copy.
