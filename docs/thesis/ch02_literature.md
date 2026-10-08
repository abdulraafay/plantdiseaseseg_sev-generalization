# Chapter 2 — Literature Review

> **Draft.** Prose complete; citations are given author–year and key to the
> entries in `references.bib` (57 verified sources). The final `.docx` converts
> these to the numbered IEEE style. Where a source is cited, the claim attributed
> to it is stated at the level the source supports; no numeric result is quoted
> unless it is reported in the source.

## 2.1 Plant-disease recognition from images

Automated plant-disease recognition began as a classification problem: given a
photograph of a leaf, assign it to one of a fixed set of disease or healthy
classes. The modern phase of this work was enabled by datasets that made
supervised learning practical. The most influential is PlantVillage (Hughes and
Salathé 2015), a collection of tens of thousands of single-leaf images captured
under controlled, laboratory-like conditions and organised into crop/disease
categories. Its scale and clean labelling made it a standard benchmark, and
early deep-learning studies on it reported very high accuracies: Mohanty et al.
(2016) trained convolutional networks on PlantVillage and found that accuracy
remained high when the model was tested on images from the same controlled
distribution, but fell markedly when tested on images taken under different,
real-world conditions. Ferentinos (2018) likewise reported strong results with
well-known classification backbones on PlantVillage and similar curated data.

That gap between curated and field imagery is the recurring theme of the
literature. PlantDoc (Singh et al. 2020) was assembled explicitly to represent
in-the-wild conditions and showed that performance drops when the domain becomes
realistic. Barbedo (2016, 2018) reviewed the practical obstacles to visible-range
identification and showed that dataset size and *variety* — not merely dataset
volume — govern how well a model transfers. The consensus is that classification
accuracy on a curated dataset overstates what a deployed system will achieve.

Two limitations motivate this thesis. First, classification answers *which*
disease is present but not *how much* of the plant is affected; severity is a
regression-like quantity that classification discards. Second, the datasets that
made classification feasible are largely scraped from the web, and their
provenance introduces label noise and near-duplicates that can inflate reported
accuracy. The second issue is treated in §2.5; the first is the subject of the
next section.

## 2.2 From classification to segmentation and severity

Semantic segmentation replaces the single image label with a per-pixel mask that
assigns each pixel to a class such as *healthy tissue* or *diseased tissue*. Once
a mask exists, a severity estimate can be read off as the diseased fraction of
the image. This is attractive because it localises *and* quantifies in one
operation, and because the mask is inspectable in a way a scalar output is not.

Severity itself needs to be defined carefully, and the literature is not
uniform. Two definitions recur. *Leaf-relative* severity is the diseased
fraction of the leaf region only; it is the closer analogue of the agronomic
concept of the proportion of leaf area affected. *Image-relative* severity is
the diseased fraction of the entire image, including background. The two agree
only when the leaf fills the frame. This thesis uses the image-relative
definition and treats it explicitly as a **proxy**: a summary of the visible
diseased pixel proportion, not a biological measurement of yield loss. That
distinction is maintained throughout because it constrains which conclusions are
permitted.

On the measurement side, Wang et al. (2017) demonstrated image-based severity
estimation with deep networks, and Wiesner-Hanks et al. (2019) pushed detection
to millimetre resolution from aerial photographs. Bock et al. (2020) provide the
most relevant review: they document that even trained human assessors estimate
severity with substantial bias and variability, and they survey the shift from
visual estimates towards automated, sensor-based measurement. That review is the
reason this thesis reports the *error of the severity proxy* as a first-class
result rather than assuming the mask makes severity free. Work on mobile and
field capture (Johannes et al. 2017; Fuentes et al. 2017) reinforces that
deployment conditions differ from training conditions, which is precisely the
shift studied here.

The dataset used in this thesis, PlantSeg (Wei et al. 2026), is a large-scale
*in-the-wild* segmentation dataset: it provides per-pixel disease masks for
images captured under uncontrolled conditions across many crops. It is therefore
the right substrate for a cross-crop severity study, and it is also the reason
the cleaning procedure of §2.5 is necessary — in-the-wild, scraped imagery is
exactly where near-duplicates concentrate.

The methodological gap in this body of work is validation. Severity systems are
frequently evaluated on the same crops they were trained on, and improvements in
segmentation overlap are assumed to translate into improvements in severity.
Whether that assumption survives a change of crop is rarely tested directly.

## 2.3 Segmentation architectures

The architectures used in this thesis span four families, and the literature
explains why each is a reasonable choice.

**Encoder–decoder convolutional networks.** The fully convolutional network
(Long et al. 2015) showed that a classification backbone could be turned into a
dense predictor, and U-Net (Ronneberger et al. 2015) introduced the symmetric
encoder–decoder with skip connections that remains the default for biomedical
and, by extension, plant segmentation. V-Net (Milletarì et al. 2016) extended
this to volumetric data with a Dice-based objective. Deep residual learning (He
et al. 2016) supplied the backbone that made deeper encoders trainable and is the
foundation of the ResNet-50 variants used here.

**Atrous and multi-scale models.** DeepLabV3 (Chen et al. 2017) introduced atrous
(dilated) convolution and the atrous spatial pyramid pooling module to capture
context at multiple scales without loss of resolution; DeepLabV3+ (Chen et al.
2018) added a decoder and separable convolutions. These models are strong
general-purpose segmenters and are a natural baseline for disease masks, where
lesion size varies widely.

**Transformers.** The vision transformer (Dosovitskiy et al. 2020) recast
recognition as sequence modelling over image patches, and Swin (Liu et al. 2021)
restored a hierarchical, windowed structure. SegFormer (Xie et al. 2021) is
designed specifically for segmentation: a hierarchical transformer encoder
without positional encoding, paired with a lightweight all-MLP decoder. Its
absence of hand-crafted positional encoding is sometimes argued to aid
resolution and domain changes, which makes it an interesting cross-crop subject.
TransUNet (Chen et al. 2021) showed that transformer encoders can be combined
with U-Net-style decoders for medical segmentation, a common template for
transfer to other biological imagery.

**Modern convolutional backbones.** ConvNeXt (Liu et al. 2022) revisited the
ResNet design in light of transformer-era training practices and demonstrated
that a well-tuned convolutional network can match transformer accuracy. This
matters for the present study because it means an architecture comparison is not
merely "CNN versus transformer": ConvNeXt-B is included as a strong modern
convolutional contender alongside SegFormer.

**Promptable foundation models.** Segment Anything (Kirillov et al. 2023)
reframed segmentation as a promptable task and produced a model that segments
arbitrary objects without task-specific training. Adapting such models to plant
disease is an active area; EMSAM (Li et al. 2025) is a multi-scale, adapter-based
adaptation of SAM for leaf-disease segmentation. These models are relevant as
future work rather than as the core comparison, because their zero-shot behaviour
under a new crop is not yet well characterised.

Two practical components are shared across architectures. Class imbalance
between healthy and diseased pixels is severe, motivating the focal loss (Lin
et al. 2017) and the generalised Dice loss (Sudre et al. 2017). And regularisation
by input mixing (Zhang et al. 2017) is a standard stabiliser. The training recipe
used here draws on both.

## 2.4 Domain shift and generalisation

Domain shift is the change in data distribution between training and deployment.
Ben-David et al. (2009) gave the foundational theory, bounding target error in
terms of source error and a divergence between the domains. A large literature
followed on *adaptation*: domain-adversarial training (Ganin et al. 2015),
correlation alignment (Sun et al. 2016) and adversarial discriminative adaptation
(Tzeng et al. 2017). These methods assume access to unlabelled target data, which
is not the setting of this thesis: the held-out crop is unseen at training time.

The *generalisation* setting is closer. Hendrycks and Dietterich (2019)
benchmarked robustness to common corruptions and found accuracy degrades
substantially under shifts that leave semantics intact. WILDS (Koh et al. 2021)
curated real-world distribution shifts across domains, and DomainBed (Gulrajani
and Lopez-Paz 2021) showed that, under a fair comparison, plain empirical risk
minimisation is a hard baseline to beat — an important caution against assuming
that a specialised domain-generalisation method will help. Invariant risk
minimisation (Arjovsky et al. 2019) and group distributionally-robust
optimisation (Sagawa et al. 2020) target worst-case performance across groups but
require group structure and do not consistently win on realistic benchmarks.

A parallel strand concerns the reliability of the benchmarks themselves.
Torralba and Efros (2011) argued that datasets encode their own biases; Recht
et al. (2019) showed that classifiers lose accuracy on a freshly collected
ImageNet test set; and Beyer et al. (2020) found that a fraction of ImageNet
validation labels are themselves questionable. Together these results justify
scepticism about in-distribution numbers and motivate a protocol that removes a
whole crop from training rather than relying on a random split.

A practical alternative to explicit domain-generalisation objectives is data
augmentation. The survey of Shorten and Khoshgoftaar (2019) catalogues the
standard transformations, and a sequence of methods automated their selection:
Cutout (DeVries and Taylor 2017), AutoAugment (Cubuk et al. 2018), RandAugment
(Cubuk et al. 2020), CutMix (Yun et al. 2019) and TrivialAugment (Müller et al.
2021). Generative models offer a stronger form of augmentation by synthesising
new appearances: generative adversarial networks (Goodfellow et al. 2014) and
unpaired image-to-image translation (Zhu et al. 2017) can in principle render a
diseased leaf in the visual style of another species. This thesis uses a three-
rung augmentation ladder — a plain baseline, standard photometric and geometric
augmentation, and a stronger photometric/geometric setting — and asks whether
more augmentation buys cross-crop robustness. The literature predicts only a
partial benefit, since augmentation enlarges the appearance distribution without
introducing the structural variation of a genuinely new species.

For plant imagery, the natural analogue of a domain is the **crop species**:
leaf shape, colour, venation, background and lighting all vary between species,
so a model trained on some crops and tested on another is operating under a
genuine shift. Leave-one-crop-out (LOCO) evaluation makes this explicit and is
the primary cross-crop protocol in this thesis. The open question the literature
leaves is not whether cross-crop performance drops — it does — but whether it
drops *uniformly* across the tasks of localisation and severity, or whether the
two fail differently. That is RQ3.

## 2.5 Data leakage and duplicate removal in scraped datasets

Public plant-disease datasets are frequently assembled by scraping image search
results, which produces two well-documented pathologies. The first is
near-duplication: the same photograph, or a lightly edited copy, appears several
times, sometimes under different labels. The second is label error. Northcutt
et al. (2021) found pervasive label errors in widely used test sets, enough to
change benchmark rankings. Barz and Denzler (2020) addressed the duplication
problem directly: after purging near-duplicates from CIFAR, they found that
reported accuracies dropped and that models were partly memorising rather than
generalising. Their result is the clearest precedent for the claim that
near-duplicates inflate random-split performance.

Duplicate detection commonly uses perceptual hashing. Difference hashing (dHash)
reduces an image to a small binary fingerprint that is robust to minor scaling,
compression and brightness changes; candidates whose fingerprints fall within a
small Hamming distance are then confirmed at the pixel level. This thesis adopts
a two-stage test of exactly this shape — a perceptual-hash candidate stage
followed by a pixel-level confirmation using mean absolute difference (MAD) —
and additionally removes crops and diseases below minimum support (at least two
diseases per crop and at least fifty images per class). The justification for
each stage comes from the literature above: hashing to catch the candidates
efficiently, pixel confirmation to avoid discarding genuinely distinct images,
and support floors so that per-class statistics are not computed from samples too
small to be meaningful.

This step is not cosmetic. If duplicates remain, a random split can place a
near-copy of a test image in the training set, and every downstream number —
in-domain and cross-crop alike — becomes an optimistic estimate. The cleaning
procedure is therefore a precondition for the generalisation claims in Chapters
5 and 6, not a preprocessing detail.

## 2.6 Uncertainty and referral

If a model cannot be trusted under a new crop, it is useful for it to *say so*.
The literature offers several sources of uncertainty. Monte-Carlo dropout (Gal
and Ghahramani 2016) treats dropout at test time as approximate Bayesian
inference; deep ensembles (Lakshminarayanan et al. 2017) train several models and
use their disagreement. Both are principled but multiply inference cost.
Cheaper single-pass scores include the maximum softmax probability (Hendrycks and
Gimpel 2017) and predictive entropy. Calibration (Guo et al. 2017) and the
decomposition of uncertainty into aleatoric and epistemic parts (Kendall and Gal
2017) provide the vocabulary for interpreting these scores.

Turning a score into a decision is the domain of selective prediction. Geifman
and El-Yaniv (2017) formalised risk–coverage curves, in which a model may abstain
on the fraction of inputs it judges least reliable; the curve trades the coverage
of retained predictions against the error on them. This is the framework behind
the *referral* analysis in this thesis, where the highest-uncertainty
predictions are routed to a human reviewer.

The critical caveat is Ovadia et al. (2019), who evaluated predictive uncertainty
under dataset shift and found that calibration and uncertainty quality degrade as
the shift grows. The setting here — a wholly unseen species — is a large shift,
so it cannot be assumed that in-domain uncertainty behaviour carries over. The
open question, and RQ4, is whether uncertainty-based referral still enriches for
erroneous severity predictions when the shift is a new crop, or whether the
scores become uninformative exactly when they are most needed.

## 2.7 Summary and gap

The literature establishes three things. Segmentation architectures are mature
and accurate on the crops they are trained on, across convolutional and
transformer families. Severity can be estimated from segmentation, but its
accuracy is constrained by segmentation quality and by the definition of
severity chosen, and it is validated less rigorously than classification.
Distribution shift is real, widely studied for adaptation, and only partially
solved for generalisation — with the recurring warning that in-distribution
numbers overstate deployment performance, and that cleaning duplicated data is a
precondition for any generalisation claim.

What is missing is a controlled study that holds the training recipe fixed
across architectures and asks whether *severity*, as distinct from
*localisation*, survives deployment on an unseen crop — together with the
diagnostic work to explain the failure when it occurs, and an evaluation of
whether uncertainty can flag the unreliable cases. That gap is the subject of
this thesis. Chapter 3 describes the data and the cleaning procedure that make
the question well posed; Chapter 4 sets out the methodology; Chapters 5 and 6
report the in-domain and cross-crop results.
