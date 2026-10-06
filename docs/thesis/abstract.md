Plant diseases cause an estimated 20–40% of global crop yield losses each year,
and quantifying how much of a plant is affected is needed for proportionate
treatment. Most computer-vision systems detect or classify disease from
controlled, single-leaf images and report only its presence. This thesis asks a
different question: when a segmentation model is trained on some crops and then
deployed on a crop it has never seen, does it still *localise* disease, and does
the severity number it produces remain trustworthy?

The work uses the PlantSeg dataset of in-the-wild images with expert-verified
disease masks. Because web-scraped data reuses the same photograph under
different labels, near-duplicates are removed by an image fingerprint (a 64-bit
dHash) confirmed by a pixel-level difference test (MAD ≤ 1), and only crops with
at least two diseases of at least 50 images are kept, giving 14 crops and 58
disease classes. Severity is defined throughout as an *image-relative
disease-pixel-proportion proxy* — the fraction of an image's pixels that are
diseased — and not as a leaf-area severity measurement.

Models are evaluated in-domain and under leave-one-crop-out (LOCO) cross-crop
validation. In-domain, four architectures (U-Net, DeepLabV3+, SegFormer and
ConvNeXt-B) localise disease well (foreground Dice 0.74–0.81) and estimate the
severity proxy reliably (R² 0.65–0.78). Under LOCO, localisation degrades only
modestly (foreground Dice 0.77 → 0.65) while the severity proxy degrades
substantially (R² 0.65 → 0.13): on four of the fourteen crops the model is worse
than simply predicting that crop's mean severity. The degradation is strongly
associated with segmentation error rather than with a constant offset, and
holding out a single disease while keeping its crop is far milder (R² ≈ 0.45),
which indicates that the unseen crop's appearance is the main driver. A stronger
backbone reduces but does not remove the effect. The thesis closes by testing
whether the model can flag the predictions on which it is likely to be
unreliable.
