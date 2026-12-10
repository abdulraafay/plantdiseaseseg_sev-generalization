# Chapter 2 — Literature Review

## 2.1 Introduction

This review starts with image-based plant-disease recognition and then narrows to
segmentation and severity estimation. It covers the architectures compared in
this thesis, domain shift and generalisation, duplicated images in scraped
datasets, and uncertainty-based referral. The final section identifies the gap that
the thesis addresses.

The review was assembled through structured searches of Scopus and OpenAlex
between August and December 2026. Five strings covered segmentation, severity,
cross-crop and disease shift, uncertainty and referral, and the four architectures
(Table 2.1). Both databases were restricted to 2015–2026, English-language
articles, conference papers and reviews. Full texts were obtained through the
publisher platforms and the LJMU library link resolver; IEEE Xplore and
ScienceDirect supplied the IEEE and Elsevier papers, and the resolver routed the
remaining publishers.

Scopus returned 4,618 records and OpenAlex 5,325. After duplicate removal, 5,888
unique records were screened by title and abstract (Table 2.2). The topic search
contributed 11 of the 80 included sources; classification and detection
benchmarks such as PlantVillage and PlantDoc fall outside the scope of the five
strings. A further 13 plant-disease sources were identified through citation
chasing, background reading and a targeted 2026 scan, and each was verified by a
known-item search in OpenAlex (a title or DOI lookup used to verify a source
already identified by citation chasing or background reading, not a topic
search). The remaining 56 are methods, statistics, software or domain-shift
papers identified by citation chasing. The final list contains 80 sources. AI
was used only for grammar checking and exploratory scoping, and every included
source was retrieved from the databases or the publishers.

Table 2.1 — Topic search strings and records returned by Scopus and OpenAlex
(2015–2026; articles, conference papers and reviews; English).
| Query | Search string | Scopus | OpenAlex |
|---|---|---:|---:|
| Q1 Segmentation | ("plant disease" OR "plant diseases" OR "leaf disease" OR "crop disease") AND (segmentation OR "semantic segmentation") | 2,449 | 2,777 |
| Q2 Severity | ("plant disease" OR "leaf disease" OR "crop disease") AND (severity OR "disease severity") AND (image OR vision OR "deep learning") | 937 | 1,182 |
| Q3 Cross-crop and shift | ("cross-crop" OR "cross-species" OR "unseen crop" OR "domain shift" OR "domain generalisation" OR "distribution shift") AND ("plant disease" OR "crop disease" OR "leaf disease") | 245 | 231 |
| Q4 Uncertainty and referral | (uncertainty OR calibration OR "out-of-distribution" OR "selective prediction") AND ("plant disease" OR "crop disease" OR "leaf disease") | 540 | 614 |
| Q5 Architectures | ("U-Net" OR "DeepLab" OR "SegFormer" OR "ConvNeXt") AND ("plant disease" OR "leaf disease" OR "crop disease") | 447 | 521 |
| Total identified | | 4,618 | 5,325 |

Table 2.2 — Search flow across Scopus and OpenAlex.
| Stage | Records |
|---|---:|
| Records identified | 9,943 |
| Duplicates removed | 4,055 |
| Records screened (title/abstract) | 5,888 |
| Full texts assessed | 80 |
| Included from the topic search | 11 |
| Verified by known-item search | 13 |
| Citation-chased methods, statistics, software and domain-shift sources | 56 |
| Total included in the review | 80 |

Inclusion criteria: peer-reviewed journal articles, conference papers and reviews,
2015–2026, English, reporting image-based plant-disease recognition, segmentation,
severity estimation or cross-domain evaluation. Seminal methods, statistical
sources and software papers were added by citation chasing.

## 2.2 Plant-disease recognition from images

Automated plant-disease recognition is often framed as classification: a leaf
photograph goes in, and one of a fixed set of labels comes out. PlantVillage
(Hughes and Salathé 2015) is a widely used collection of tens of thousands of
single leaves photographed under controlled conditions and sorted into crop and
disease categories. Mohanty et al. (2016) trained convolutional networks on it
and reported very high accuracy. Ferentinos (2018) reported 99.53% on a curated
database of 87,848 images.

Accuracy figures from curated collections are difficult to compare. Ferentinos
(2018) used 87,848 images, while Mohanty et al. (2016) used a smaller set and a
different split, so the two numbers describe different tasks. PlantDoc
(Singh et al. 2020) was assembled specifically to represent in-the-wild
conditions, and it made the drop visible. Barbedo (2016, 2018) reviews the
image-analysis pipeline and shows that background, capture conditions and symptom
variability each contribute error. Both the size and the variety of the training
set limit what a deep model can learn; a large collection with little variety can
add less than its size suggests. A benchmark score is therefore a property of the
dataset as much as of the model, which is why the present study fixes the corpus
and the split before comparing architectures.

The same logic applies to crops. A corpus with many images from a few crops can
be large and narrow at once. The corpus used here, PlantSeg, is large in image count but uneven in crop
coverage, which is why the per-crop analysis is
reported alongside the pooled result. A pooled average would give Wheat, with
1,080 images, more influence than Garlic, with 158.

The move from laboratory to field also changed the unit of analysis. Early systems
classified a single detached leaf; later systems detected lesions in a photograph
of a plant; the present task segments every pixel in a field image. Each step adds
nuisance variation that the previous step controlled, because background,
occlusion and scale change. The literature on classification therefore cannot be
read as a literature on segmentation, and the thesis treats segmentation as a
separate problem with its own failure modes.

Label quality is a second limitation. A field image can contain several diseases,
healthy tissue, soil and shadow, so the label describes the dominant disease, not
every lesion in the frame. Northcutt et al. (2021) show that test-set labels can
themselves be wrong often enough to change benchmark rankings, and Barz and Denzler
(2020) show the same for near-duplicates. The corpus used here is not immune, which
is why the duplicate and support filters are documented and why severity is defined
from the masks rather than from a human score.

Cross-crop classification has recently been addressed directly. Wu, Z. et al. (2026)
separate disease semantics from crop appearance with a text-guided disentanglement
framework and report 74.29% top-1 accuracy on unseen crop domains, against 98.04%
on seen domains. Cai et al. (2026) report 88.99% on maize and 95.23% on potato for
unseen crops. Both results are for classification, and both are measured under
matched acquisition conditions; Cai et al. caution that their transfer is not
evidence of field robustness. They narrow the classification gap without answering
the severity question.

Classification answers which disease is present, not how much of the plant is
affected. Severity is a regression-like quantity, and a class label discards it.
Many public datasets are scraped from the web, so they can also carry label noise
and near-duplicates that inflate reported accuracy (Singh et al. 2020; Northcutt
et al. 2021; Barz and Denzler 2020). The next section turns to segmentation and
severity; Section 2.6 returns to the duplicate problem.

## 2.3 From classification to segmentation and severity

Semantic segmentation replaces the single label with a per-pixel mask that marks
each pixel as healthy or diseased. A mask is more useful than a label in two
respects: it localises the disease, and the diseased fraction of the image can be
read directly from it as a severity figure. The mask can also be inspected, which
a single scalar cannot.

Severity has to be defined before it can be measured, and the literature does not
use a single definition. Two are common (Bock et al. 2020; Chiang and Bock 2021). Leaf-relative severity counts the
diseased fraction of the leaf alone and comes closest to the agronomic idea of the
proportion of leaf area affected. Image-relative severity counts the diseased
fraction of the whole image, including background. The two agree only when the
leaf fills the frame. This thesis uses the image-relative definition and treats it
explicitly as a proxy: a summary of the visible diseased pixel proportion, not a
biological measurement of yield loss. The distinction matters because it limits
what can be concluded later.

Two further measurement points matter. Lin (1989) provides the concordance
coefficient that separates precision from scale and location, which matters
because a severity score can correlate with the truth while being systematically
compressed.

Wang et al. (2017) showed that deep networks can classify disease severity into
four stages on controlled PlantVillage images,
and Wiesner-Hanks et al. (2019) detected disease at millimetre resolution from
aerial photographs. A key review is Bock et al. (2020), who document
that even trained human assessors estimate severity with substantial bias and
variability, and who trace the field's shift from visual estimation towards
automated, sensor-based measurement. That review is the reason the error of the
severity proxy is reported as a result in its own right, instead of assuming that a mask makes severity free. Work on robust detection (Fuentes et al. 2017) and mobile capture (Johannes et al.
2017) makes the same point from another direction: deployment conditions are not
training conditions.

Ordinal classification and continuous regression answer different questions. An
ordinal model reports a stage, which suits a categorical decision such as whether
to spray; a continuous proxy suits a decision about amount. The two also fail
differently: an ordinal model can be wrong at a boundary while close in amount,
and a continuous model can be close on average while ranking images poorly. This
thesis uses a continuous proxy because the question is whether the amount
survives a new crop.

PlantSeg (Wei et al. 2026), the dataset used here, is a large in-the-wild
segmentation corpus with per-pixel disease masks, uncontrolled capture and many
crops. The corpus is a suitable basis for a cross-crop severity study. It also makes the cleaning procedure in Section 2.6 necessary, because scraped, in-the-wild imagery is exactly where near-duplicates accumulate.

The weakest part of this work is validation. Severity systems are often tested on
the crops they were trained on, and a gain in overlap is assumed to carry over to
a gain in severity. Whether that holds when the crop changes is rarely tested.
Thakur et al. (2026) illustrate the pattern: an Attention U-Net and severity-aware
fusion classifier reach 98.24% accuracy on potato leaves, but the evaluation is a
70/15/15 split of PlantVillage potato images.

Three split families answer different questions. A random split asks whether the
model can interpolate, a cross-crop split whether it transfers to a new species,
and a cross-disease split whether it transfers to a new class within a known
species. The present study reports the cross-crop and cross-disease cases and
keeps the training recipe fixed, so the comparison is not confounded by a change
of backbone or schedule.

Evaluation is another source of incomparability. Pixel accuracy is dominated by
the background when the lesion is small, while Dice and IoU weight the positive
class more heavily. Studies that report only pixel accuracy can therefore look
better than studies that report Dice, without any difference in the model. Müller
et al. (2022) recommend a standardised metric set and warn that class imbalance
can make a metric rank a poor model highly. Cheng et al. (2021) show that boundary
quality and region quality can diverge. The thesis reports foreground Dice and IoU
for localisation and leaves boundary metrics out because the severity proxy
depends on region overlap.

## 2.4 Segmentation architectures

Four families of architecture are used in this thesis. Each was chosen for a
reason, not for convenience.

**Encoder–decoder convolutional networks.** The fully convolutional network (Long
et al. 2017) showed that a classification backbone could be converted into a dense
predictor, and U-Net (Ronneberger et al. 2015) added the symmetric encoder–decoder
with skip connections that became widely used for biomedical segmentation and,
by extension, for plants. V-Net (Milletari et al. 2016) applied the idea to
volumetric data with a Dice-based objective. Deep residual learning (He et al.
2016) then provided the backbone that made deeper encoders trainable. The ResNet-50 variants used here derive from it.

**Atrous and multi-scale models.** DeepLabV3 (Chen et al. 2017) revisited atrous
convolution and augmented the atrous spatial pyramid pooling module, which
captures context at several scales without sacrificing resolution. DeepLabV3+ (Chen et al. 2018) added a
decoder and separable convolutions. These are strong general-purpose segmenters
and a natural baseline when lesion size varies as much as it does in disease
imagery.

**Transformers.** The vision transformer (Dosovitskiy et al. 2021) recast
recognition as sequence modelling over image patches, and Swin (Liu et al. 2021)
restored a hierarchical, windowed structure. SegFormer (Xie et al. 2021) was
designed for segmentation specifically: a hierarchical transformer encoder without
positional encoding, paired with a lightweight all-MLP decoder. Its lack of
hand-crafted positional encoding avoids the interpolation of positional codes
when the testing resolution differs from training, which makes it an interesting
subject for the cross-crop experiments. TransUNet (Chen et al. 2024) showed that transformer encoders can be
paired with U-Net-style decoders.

**Modern convolutional backbones.** ConvNeXt (Liu et al. 2022) reworked the ResNet
design in the light of transformer-era training practice and showed that a
well-tuned convolutional network can match transformer accuracy. This matters here
because it means the architecture comparison is about more than convolution versus attention. ConvNeXt-B is therefore included as a strong modern
convolutional contender alongside SegFormer.

**Promptable foundation models.** Segment Anything (Kirillov et al. 2023)
reframed segmentation as a promptable task and produced a model that segments
arbitrary objects without task-specific training. Adapting such models to plant
disease is active work. EMSAM (Li et al. 2025) is a multi-scale, adapter-based
adaptation of SAM for leaf-disease segmentation. This family is treated as future
work rather than as part of the core comparison, because its behaviour zero-shot
on a new crop is not yet well characterised.

The four architectures differ in inductive bias as well as in accuracy. U-Net
favours precise boundaries through local convolutions and skip connections;
DeepLabV3+ enlarges the receptive field without losing resolution; SegFormer
models long-range context through attention but needs more data; ConvNeXt-B tests
whether attention itself is necessary. The comparison therefore asks whether the
extra capacity and context of the newer models are worth their cost under a fixed
budget. The head is held constant where possible so that the backbone is the
variable under test.

All four families share two practical ingredients. The imbalance between healthy
and diseased pixels is severe, which motivates the focal loss (Lin et al. 2020)
and the generalised Dice loss (Sudre et al. 2017). Mixing inputs as a regulariser
(Zhang et al. 2018) has also become a common practice. The training recipe
used here draws on both.

Pretraining is a second design axis. ImageNet weights provide low-level filters
and a general visual vocabulary, but they do not provide plant-specific colour or
texture. Whether that general vocabulary transfers to leaves is an empirical
question, and it is the reason the thesis includes a from-scratch arm. The
comparison is compute-matched, so it measures what pretraining buys under the same
schedule, not what it could buy with unlimited training. A from-scratch model may
need more iterations to converge, so the result is a statement about a fixed
budget.

Cross-species segmentation has also been benchmarked. ReLeaf compares one-stage,
two-stage and transformer detectors across four leaf-segmentation datasets and a new
23-species benchmark. A model trained on all four source datasets reaches 83.9%
mAP50-95 on their test sets but 40.2% on the new benchmark (Martinko et al. 2026).
The drop shows that species and recording setup remain a barrier for segmentation,
but the task is leaf segmentation, not disease severity.

Three 2026 studies are relevant. Chen et al. (2026) adapt a DinoV3 encoder to
lesion segmentation and report 78.31% IoU on coffee and strong black-gram results,
but each dataset is split at the image level. AgriMamba (Wu, Q. et al. 2026)
reports 93.36% mIoU and 97.20% grading accuracy on a 16-crop, 10,350-image dataset,
also with a random split. Romero-Benavides et al. (2026) reach Dice 0.91 and LCCC
0.95 for coffee-rust severity, but in one crop. None isolates an unseen crop.

## 2.5 Domain shift and generalisation

Domain shift is the change in data distribution between training and deployment.
Ben-David et al. (2009) gave the foundational theory, bounding target error in
terms of source error and a divergence between the two domains. A large literature
on adaptation followed: domain-adversarial training (Ganin et al. 2016),
correlation alignment (Sun and Saenko 2016) and adversarial discriminative adaptation
(Tzeng et al. 2017). All of these assume access to unlabelled target data, which
is not the setting here. The held-out crop is unseen at training time, and no
images of it are available.

Shift is not a single phenomenon. Covariate shift changes the appearance of the
input while the disease concept is fixed. Concept shift changes the mapping from
appearance to label. In plant imagery, a new cultivar with a different leaf shape
is largely covariate, while a lesion pattern that means one disease in one species
and another disease in a second species is concept shift. Leave-one-crop-out
evaluation contains both, because the held-out crop contributes new appearance and
new diseases. The leave-disease-out sweep keeps the crop and removes the disease,
which isolates the concept-shift component. Neither protocol is a complete model
of deployment, but together they separate mechanisms that a random split would
confound.

The generalisation setting is closer. Hendrycks and Dietterich (2019) benchmarked
robustness to common corruptions and found that accuracy degrades substantially
under shifts that leave semantics intact. WILDS (Koh et al. 2021) curated
real-world distribution shifts across several domains. DomainBed (Gulrajani and
Lopez-Paz 2021), comparing methods under a common protocol, found that plain
empirical risk minimisation is a hard baseline to beat, which is a useful warning
against assuming that a specialised generalisation method will help. Invariant
risk minimisation (Arjovsky et al. 2019) and group distributionally robust
optimisation (Sagawa et al. 2020) target worst-case performance across groups, but
they require group structure and do not win consistently on realistic benchmarks.

The practical lesson is that a specialised method must be shown to help on the
target shift. This thesis does not propose a new generalisation algorithm. It asks
what happens to a standard segmentation pipeline under a domain-natural shift and
treats the result as a baseline for such methods. A method that beats a carefully
tuned ERM baseline on this corpus would be a stronger result than one that beats
an untuned baseline.

A parallel strand asks how trustworthy the benchmarks themselves are. Torralba and
Efros (2011) argued that datasets encode their own biases. Recht et al. (2019)
showed that classifiers lose accuracy on a freshly collected ImageNet test set.
Beyer et al. (2020) found that a fraction of ImageNet validation labels are
themselves questionable. Together these results justify scepticism about
in-distribution numbers, and they are the reason a whole crop is removed from training instead of trusting a random split.

Augmentation is a practical alternative to explicit domain-generalisation
objectives. Shorten and Khoshgoftaar (2019) catalogue the standard
transformations, and a sequence of methods automated their selection: Cutout
(DeVries and Taylor 2017), AutoAugment (Cubuk et al. 2019), RandAugment (Cubuk et
al. 2020), CutMix (Yun et al. 2019) and TrivialAugment (Müller and Hutter 2021).
Generative models offer a stronger form of the same idea by synthesising new
appearances: GANs (Goodfellow et al. 2020) and unpaired image-to-image translation
(Zhu et al. 2017) can generate images in a new visual style. Whether this can
produce a realistic diseased leaf in another species' appearance is an open
question and is not tested here. This thesis uses a three-rung augmentation ladder: no
augmentation, standard photometric and geometric augmentation, and a stronger
setting. It asks whether more augmentation improves cross-crop robustness. The
literature predicts only a partial benefit, because augmentation widens the
appearance distribution without introducing the structural variation of a
genuinely new species. Photometric and geometric transforms change colour, pose
and scale but not leaf anatomy, so they cannot teach the vein pattern of a new
species. Generative augmentation can synthesise new appearances, but a synthetic
lesion may be anatomically implausible. Augmentation is therefore a robustness
tool, not a substitute for new species. The ablation in Chapter 5 tests that
expectation.

For plant imagery, the natural analogue of a domain is the crop species. Leaf
shape, colour, vein pattern, background and lighting all change from one species
to the next, so a model trained on some crops and tested on another faces a real
shift. Leave-one-crop-out evaluation makes that shift explicit and is the primary
protocol here. Performance drops when the data move from controlled to field
conditions (Singh et al. 2020), and cross-crop classification drops too (Wu, Z. et
al. 2026; Cai et al. 2026). What is open is whether the drop is uniform across
localisation and severity, which is the subject of RQ1 and RQ2.

Severity under domain shift has been approached as ordinal grading rather than
continuous measurement. Yuan et al. (2026) report 90.6% four-level severity grading
in-domain and an 82.1% true-positive rate for open-set recognition on Leaf-CG, a
441,448-image corpus spanning 59 species. The result shows that severity can be
graded under shift, but a four-level label is not the continuous mask ratio used
here, and the study does not hold out a whole crop while measuring localisation and
severity together.

## 2.6 Data leakage and duplicate removal in scraped datasets

Public plant-disease datasets are often assembled by scraping image-search
results, which can produce two problems: near-duplication, where the same
photograph or a lightly edited copy appears more than once, sometimes under
different labels, and outright label error.
Northcutt et al. (2021) found pervasive label errors in widely used test sets,
enough to change benchmark rankings. Barz and Denzler (2020) addressed duplication
directly: after removing near-duplicates from CIFAR, reported accuracies fell, and
the models turned out to have been partly memorising instead of generalising.
Their result is a clear precedent for the claim that near-duplicates inflate
random-split performance.

Duplicate detection usually relies on perceptual hashing. A perceptual hash
such as dHash reduces an image to a small binary fingerprint designed to survive
minor scaling, compression and brightness changes. Candidates whose fingerprints
fall within a small Hamming distance are then confirmed at pixel level. This study
uses a two-stage test of that form: a hash candidate stage, followed by pixel-level
confirmation using mean absolute difference (MAD). Diseases with fewer than fifty
images are also dropped. The nine single-disease crops that remain are used only
in the disease-holdout sweep.

Perceptual hashing is one point in a family of duplicate-detection methods. Exact
hashes catch byte-identical files but miss resizing and recompression.
Embedding-based methods compare deep features and can catch semantic
near-duplicates, but they need a threshold and a reference model. The two-stage
design used here favours a low false-positive rate, because a false merge would
remove a valid image while a missed duplicate would inflate the test score.

The support floor is a separate decision from duplicate removal. A class measured
on a handful of images produces an interval too wide to interpret, and a model
cannot learn a disease from a few examples. Dropping such classes changes the
corpus, but keeping them would make the per-class results uninformative. The
thesis reports the exact counts so that the trade-off is visible, and it keeps the
single-disease crops for the leave-disease-out sweep, where they are still usable
as folds.

Cleaning is therefore a precondition for the generalisation claims in Chapter 5:
if duplicates remain, a random split can place a near-copy of a test image in the
training set, and every downstream number becomes optimistic.

## 2.7 Uncertainty and referral

If a model cannot be trusted under a new crop, it would help if it could say so.
The literature offers several sources of uncertainty. Monte-Carlo dropout (Gal and
Ghahramani 2016) treats dropout at test time as approximate Bayesian inference. Deep ensembles (Lakshminarayanan et al. 2017) train several models and use their
disagreement. Both are principled, and both multiply inference cost. Cheaper
single-pass scores include the maximum softmax probability (Hendrycks and Gimpel
2017) and predictive entropy. Calibration (Guo et al. 2017) and the separation of
uncertainty into aleatoric and epistemic parts (Kendall and Gal 2017) supply the
vocabulary for interpreting any of these scores.

Turning a score into a decision is the domain of selective prediction. Geifman and
El-Yaniv (2017) formalised risk–coverage curves, in which a model may abstain on
the inputs it judges least reliable. The curve trades the coverage of retained
predictions against the error on them. That is the framework behind the referral
analysis in this thesis, where the highest-uncertainty predictions go to a human
reviewer.

The framework assumes only that the ranking is informative, not that the score is
calibrated. That is why the thesis evaluates referral with risk–coverage rather
than a fixed threshold.

Calibration and out-of-distribution detection are related but distinct. A
calibrated model reports probabilities that match observed frequencies in-distribution. An OOD detector ranks inputs by how unlike the training
distribution they are. A model can be well calibrated in-domain and still fail to
flag a new crop, because the new crop is not a rare event in the training
distribution but a different one. The thesis therefore evaluates uncertainty in
two ways: as a detector of the unseen crop and as a ranking signal for severity
error. The second is the operational question, because a grower needs to know
which images to review, not only which crop is new.

The most important caveat is Ovadia et al. (2019), who evaluated predictive
uncertainty under dataset shift and found that calibration and uncertainty quality
degrade as the shift grows. A wholly unseen species is a large shift, so there is
no reason to assume that in-domain uncertainty behaviour carries over. The open
question, and RQ4, is whether referral still enriches for erroneous severity
predictions when the shift is a new crop, or whether the scores become
uninformative when they are most needed.

## 2.8 Summary and gap

Three conclusions emerge from this literature. First, segmentation architectures
are mature and accurate on the crops they are trained on, across both the
convolutional and transformer families. Second, severity can be read from a
segmentation, but its accuracy is limited by segmentation quality and by the
definition of severity chosen, and it is validated far less rigorously than
classification. Third, distribution shift is real and heavily studied for
adaptation, but only partly solved for generalisation. In-distribution numbers
therefore overstate deployment performance, and duplicated data must be cleaned
before any generalisation claim can be made.

Recent work has made cross-crop classification, cross-species segmentation and
single-crop field severity active areas (Wu, Z. et al. 2026; Cai et al. 2026; Chen
et al. 2026; Martinko et al. 2026; Romero-Benavides et al. 2026; Yuan et al. 2026).
None holds the training recipe fixed across architectures, holds out a whole crop,
and measures continuous mask-derived severity against localisation. That combination
is the subject of this thesis.

Chapter 3 sets out the methodology and Chapter 4 describes the corpus.
