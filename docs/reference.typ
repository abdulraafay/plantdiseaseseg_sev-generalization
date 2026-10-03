#set document(
  title: "PlantSeg Implementation & Thesis Reference",
  author: "Syed Abdul Raafay",
)
#set page(
  paper: "a4",
  margin: (x: 2.0cm, y: 1.9cm),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.5pt, fill: gray)
      PlantSeg Implementation & Thesis Reference
      #h(1fr)
      #datetime.today().display("[day] [month repr:short] [year]")
    ]
  },
)
#set text(size: 10pt)
#set par(justify: true, leading: 0.72em)

// ---------- theme ----------
#let c-primary = rgb("#17663a")
#let c-accent = rgb("#b4531f")
#let c-soft = rgb("#eef6f0")
#let c-soft2 = rgb("#fdf3ec")
#let c-line = rgb("#9bbfaa")
#let c-gray = rgb("#555555")

#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 16pt, weight: "bold", fill: c-primary)
#show heading.where(level: 2): set text(size: 12.5pt, weight: "bold", fill: c-primary)
#show heading.where(level: 3): set text(size: 10.8pt, weight: "bold", fill: c-accent)
#show heading: it => { v(0.5em); it; v(0.1em) }

// ---------- helpers ----------
#let callout(title, body, fill: c-soft, bar: c-primary) = block(
  width: 100%, inset: (x: 10pt, y: 7pt), radius: 3pt, fill: fill,
  stroke: (left: 3pt + bar),
  [#text(weight: "bold", fill: bar)[#title] #h(0.5em) #body],
)
#let ka(body) = callout("Key idea", body)
#let warn(body) = callout("Watch out", body, fill: c-soft2, bar: c-accent)
#let nd(body, fill: c-soft) = box(
  fill: fill, stroke: 0.7pt + c-line, radius: 3pt,
  inset: (x: 8pt, y: 5pt), text(size: 8.8pt, body),
)
#let ar = text(size: 13pt, fill: c-primary)[→]
#let diag(caption, body) = figure(
  block(width: 100%, inset: 8pt, radius: 3pt, fill: rgb("#fafcfb"),
    stroke: 0.6pt + c-line, body),
  caption: caption,
)
#let tbl(..args) = text(size: 9pt, table(..args))

// ============================================================
// TITLE PAGE
// ============================================================
#page(
  header: none,
  footer: none,
)[
  #v(3.2cm)
  #align(center)[
    #text(size: 24pt, weight: "bold", fill: c-primary)[PlantSeg Implementation]
    #v(0.1cm)
    #text(size: 24pt, weight: "bold", fill: c-primary)[& Thesis Writing Reference]
    #v(0.6cm)
    #line(length: 55%, stroke: 1pt + c-line)
    #v(0.6cm)
    #text(size: 12pt)[A single, printable A--Z guide to the concepts, formulas,]
    #text(size: 12pt)[architectures, methodology, implementation and writing]
    #v(1.6cm)
    #text(size: 11pt)[*Cross-Crop Generalisation of Deep Segmentation Models for*]
    #text(size: 11pt)[*Plant-Disease Localisation and Severity Proxying in the Wild*]
    #v(2.2cm)
    #text(size: 11pt)[Syed Abdul Raafay]
    #v(0.2cm)
    #text(size: 10pt, fill: c-gray)[MSc Research Project --- Living Document]
    #v(0.2cm)
    #text(size: 10pt, fill: c-gray)[Edition 8 · #datetime.today().display("[day] [month repr:long] [year]")]
  ]
]

#pagebreak()

// ============================================================
// TOC + how to use
// ============================================================
#outline(title: [Table of Contents], indent: 1.1em, depth: 2)

#pagebreak()

= How to Use This Reference

This document is your *single source of truth* for the project. It is written so that you can print it and keep it beside you at every step. It moves from ideas, to the maths, to real architectures, to the exact methodology for PlantSeg, to the implementation playbook, and finally to how you write the thesis.

#callout("Contents at a glance", [
  *Part I* --- deep-learning foundations and every formula you will need.\
  *Part II* --- the real segmentation architectures, explained in simple language with diagrams.\
  *Part III* --- the PlantSeg dataset and the evaluation methodology (subset, duplicate handling, LOCO folds, model selection, leakage, confounding).\
  *Part IV* --- step-by-step implementation: environment, data manifest, training, evaluation, uncertainty, export.\
  *Part V* --- the full experiment matrix, tiers, compute budget and cloud execution.\
  *Part VI* --- troubleshooting and a thesis-writing guide.\
  *Appendices* --- glossary, full parameter reference, command cheat-sheet, references.
])

#warn[
  This is a *living reference*. Concepts and methodology are stable; the experiment numbers, file paths and code snippets will be updated as we execute. Edition numbers and dates are shown on the cover. Always work from the latest edition.
]

#callout("Revision history", [
  *Edition 8 (current)* --- the cross-crop study is written up from real results. Part VII gains the leave-one-crop-out (LOCO) results: *E4* (DeepLabV3+/R50, all 14 folds) and *E13* (ConvNeXt-B, all 9 folds). The headline: cross-crop shift preserves lesion *detection* but breaks severity *calibration*, and the per-fold severity bias is predicted almost exactly by the model's precision/recall asymmetry (Pearson r = +0.946; sign agreement 23 of 23 folds). A stronger backbone narrows the generalisation gap and *rescues all four* of the primary backbone's negative-R2 folds, but does not fix the directional bias --- and can worsen it. This edition also records the loss actually used (`ce_dice`, class weights capped at 15x, Dice weight 0.5) in the Parameter Reference, and corrects the LOCO fold diagram (14 folds, not 16). The in-domain oracle control is now computed for *all 14 crops* by re-scoring the in-domain checkpoint (no training), separating two failure modes: Zucchini and Grape are intrinsically hard (in-domain R2 <= 0) while Garlic and Wheat are shift-driven; the E4c oracle entries are marked evaluation-only in the plan.\
  *Edition 7* --- architecture alignment reviewed against the proposal and all twelve quoted papers. The plan was already proposal-exact (U-Net, DeepLabV3+, SegFormer, SAM), but two gaps against the *papers* were closed: E12--E13 add the PlantSeg paper's best architecture family (ConvNeXt-B, 40.69% mIoU, against 25.08% for the DeepLabV3+ we benchmark) with a controlled head, and E11 (SAM-B + LoRA) moved from the top tier into *core* because Objective 3 names it. Measured additions: ConvNeXt-B is 208.9 GFLOPs (2.84x the primary arm, 12.5 T4-h/run) and is a cloud-only arm --- 164 s/iter on MPS. Declarations added for the lighter variants (26.7M vs the paper's 44M) and for U-Net not being a paper baseline.\
  *Edition 6* --- the cost model was audited against measurements instead of assumptions: exact FLOPs per architecture (counted by torch), measured checkpoint sizes (the best checkpoint is now weights-only, 102 MB instead of 306 MB), measured loading rates, and a new benchmark (`scripts/08_measure.py`) that times the production training step on any machine and projects each tier's hours and cost -- run it on the pod before renting. RunPod prices were checked against the published September 2026 rates.\
  *Edition 5* --- the experiment matrix is now *generated from code* rather than described in prose: 170 runs across three cumulative tiers, with a cost model, a pending-list for the unimplemented arms, and a RunPod execution workflow (`docs/cloud.md`). Also fixes two real gaps found while generating configs: the `oracle` split was implemented but rejected by the config validator, and leave-disease-out fold names were not slugged consistently (which had silently scheduled 12 folds twice).\
  *Edition 4* --- added a complete *Parameter Reference* (every config key explained in plain language) and greatly expanded the glossary, so the document can be read without prior deep-learning vocabulary. Also records the implemented training engine (iteration budget, schedule end = `max_iters`, training-domain checkpoint selection).\
  *Edition 3* --- duplicate policy frozen after mask-level verification: a two-stage criterion (identical dHash, then a native-resolution *diameter* test), with cross-crop ambiguous clusters removed entirely and same-crop ones reduced to one representative. Frozen scope revised to *58 classes* and *LOCO-14* (*7,446 images*).\
  *Edition 2* --- methodology hardened after review against the domain-generalisation literature (DomainBed, WILDS, GroupDRO): *leave-one-crop-out (LOCO)* replaces the 3-fold grouped hold-out; a *training-domain validation* rule for all model selection; *near-duplicate leakage control*; *bootstrap CIs* replace closed-form power claims; *proportional sampling for evaluation sets*; two *controls* (shuffled split, in-domain oracle); *worst-crop reporting*; *pre-registration*.\
  *Edition 1* --- first full outline (concepts, architectures, methodology, implementation, experiments, writing).
])

#ka[
  Read Part III and Part IV before touching any code. Part I--II are for understanding *why*; Parts III--V are for *doing*.
]

#pagebreak()

// ============================================================
// PART I
// ============================================================
= Part I --- Foundations of Deep Learning for Segmentation

== From classification to segmentation

*Classification* answers "what is in this image?" (one label per image). *Detection* answers "what, and where (a box)?" *Semantic segmentation* answers "what class is *every single pixel*?" --- it produces a label map the same size as the image.

Our task is semantic segmentation of plant disease: for each pixel, decide whether it belongs to a *diseased region of a specific crop--disease category*, or to *background*. From the predicted diseased pixels we derive a *severity proxy* (Section 2.8 covers the metrics).

#ka[
  Everything downstream --- severity, generalisation, uncertainty --- is built on one primitive: a per-pixel label map. Get segmentation right and the rest is bookkeeping; get it wrong and severity is meaningless.
]

== Core CNN building blocks

*Convolution.* A small learned filter (e.g. 3×3) slides over the image, multiplying and summing. It detects a local pattern (edges, textures, lesion speckles). Stacking convolutions builds a hierarchy: early layers = edges and colour; deeper layers = lesion shapes and textures.

- *Stride*: how far the filter moves. Stride 1 keeps resolution; stride 2 halves it (downsampling).
- *Padding*: zeros added so the filter can cover the border; keeps size when stride is 1.

*Receptive field.* The region of the input that influences one output pixel. It grows with depth and with stride/pooling. Large receptive field = the model "sees" more context --- essential for judging a diffuse lesion against the whole leaf.

*Pooling.* A cheap way to shrink the feature map (max or average over a window), increasing receptive field and reducing compute.

*Normalisation (BatchNorm / LayerNorm).* Stabilises and speeds up training by re-centring and re-scaling activations.

*Activation (ReLU, GELU).* Adds non-linearity --- without it, stacked convolutions would collapse into one linear operation.

*Dilated (atrous) convolution.* A filter with gaps, so it covers a larger area *without* downsampling. This is the trick behind DeepLab's multi-scale context (Part II).

== Encoder--decoder and upsampling

Segmentation needs *context* (what) and *resolution* (where). The standard solution:

- *Encoder*: repeatedly downsample while extracting deeper features ("what is here").
- *Decoder*: repeatedly upsample back to full resolution ("exactly where").
- *Upsampling*: enlarging feature maps (bilinear interpolation, or a learned transposed convolution).
- *Skip connections*: pass fine detail from early encoder layers directly to the decoder so boundaries stay sharp.

#ka[
  Encoder = understanding; decoder = drawing. Skip connections let the decoder draw sharp outlines using detail the encoder had to throw away to see the big picture.
]

== Attention and transformers

*Self-attention* lets every patch of the image compare itself with every other patch and mix the most relevant information. For an input split into patches with features $Q$ (query), $K$ (key), $V$ (value):

$ "Attention"(Q, K, V) = "softmax"(frac(Q K^T, sqrt(d))) V $

- *Q/K/V*: learned projections --- "what am I looking for", "what do I contain", "what do I pass on".
- *softmax*: turns similarity scores into weights that sum to 1.
- *Multi-head*: several attention operations in parallel, each focusing on a different kind of relationship.
- *Positional encoding*: attention is order-agnostic, so position information must be added (or implied by a hierarchical design, as in SegFormer).

#ka[
  A convolution sees a *local* window; attention can link *distant* regions. That is why transformers help with small, scattered lesions that need whole-leaf context.
]

== Transfer learning and pretraining

Training from scratch needs lots of data. *Transfer learning* reuses a model pretrained on a large dataset (usually ImageNet) and adapts it:

- *Frozen encoder*: keep pretrained weights fixed; train only the decoder. Cheap, good for small data.
- *Fine-tuning*: continue training the whole network at a low learning rate.
- *In-domain pretraining*: pretrain on related data (e.g. PlantDoc/PlantVillage) before the target task.

When you change the number of output classes (e.g. 1000 ImageNet classes → $K+1$ segmentation classes), the final classifier no longer matches and is simply re-initialised. The "shape mismatch" warning you see at load time is *expected*.

== Loss functions

Training minimises a loss that measures disagreement between prediction $hat(y)$ and truth $y$ over $C$ classes.

*Cross-entropy (CE):*
$ L_"CE" = -sum_(c=1)^C y_c log(hat(y)_c) $

*Class-weighted CE:* multiply each class by a weight $w_c$ --- raise the cost of rare classes.

*Focal loss:* down-weights easy, well-classified pixels so the model focuses on hard ones:
$ L_"focal" = -sum_c alpha_c (1 - hat(y)_c)^gamma y_c log(hat(y)_c) $, with $gamma >= 0$ (commonly 2).

*Dice loss:* directly optimises region overlap; robust to class imbalance:
$ L_"dice" = 1 - "Dice" $

#ka[
  For PlantSeg the foreground (disease) is small and rare relative to background, and classes are imbalanced. Use *weighted CE or focal* for the classes, and consider adding a *Dice* term to sharpen small-lesion overlap. The implemented choice is `ce_dice`: class-weighted CE with the weights *capped* (so one very rare class cannot dominate) plus a Dice term.
]

== Optimisation

*SGD* updates weights along the negative gradient: $theta <- theta - eta nabla L$. *Momentum* smooths the path. *Adam/AdamW* adapt the step size per parameter and converge faster but can generalise slightly worse.

*Learning-rate schedule.* The learning rate $eta$ should decay over training. A common policy is *polynomial (PolyLR)*:
$ eta_t = eta_0 (1 - t/T)^"power" $, with $power = 0.9$ typically.

*Mixed precision (AMP).* Train in 16-bit where safe and 32-bit where needed --- roughly halves memory and speeds up training with negligible accuracy loss.

#warn[
  If you shorten the total iterations $T$, you *must* also shorten the schedule end, or the learning rate will never anneal and the model stays under-trained. This is exactly the bug we fixed earlier.
]

== Evaluation metrics

Segmentation quality (predicted set $P$, ground-truth set $G$):

$ "IoU" = frac(|P ∩ G|, |P ∪ G|) , quad "Dice" = frac(2 |P ∩ G|, |P| + |G|) $

- *IoU / Dice*: 0 = no overlap, 1 = perfect. Dice is more forgiving for small regions.
- *mIoU*: mean IoU across classes --- the standard benchmark metric.
- *mAcc*: mean per-class accuracy (fraction of each class correctly classified, averaged).
- *Pixel accuracy (aAcc)*: overall fraction correct. *Misleading* when background dominates.

Severity accuracy (ground-truth ratio $S_i$, predicted $hat(S)_i$, mean $bar(S)$):

$ "MAE" = frac(1, N) sum_(i=1)^N |hat(S)_i - S_i| , quad R^2 = 1 - frac(sum_i (S_i - hat(S)_i)^2, sum_i (S_i - bar(S))^2) $

- *MAE*: average absolute error in severity (percentage points). Lower is better.
- *R²*: fraction of severity variance explained. 1 = perfect, 0 = no better than predicting the mean, negative = worse.

Uncertainty / referral:

- *AUROC*: probability that a genuinely unreliable (out-of-distribution) image gets a higher uncertainty score than a reliable one. 0.5 = random, 1 = perfect ranking.

Statistical reporting:

- *SD (standard deviation)*: how spread out repeated results are (e.g. across folds or seeds). Small SD = consistent.
- *CI (confidence interval)*: a range that likely contains the true value. "mIoU 25% (95% CI 22--28)" means we are reasonably confident the truth lies in that band.
- *Bootstrap CI*: how we actually compute CIs. Resample the test images *with replacement* about 1,000 times, recompute the metric each time, take the 2.5th and 97.5th percentiles. No formula assumptions needed, and it correctly reflects that pixels within an image are correlated.

#warn[
  The textbook sample-size formula $n approx frac(z^2 p (1 - p), e^2)$ assumes many *independent* yes/no trials. A per-class IoU is a set ratio computed over correlated pixels inside shared images, so the formula *overstates* the support a class needs and does *not* give valid CIs. Use it only for rough planning; use the *bootstrap over images* for every CI you report.
]

#ka[
  Report *mIoU/Dice with CIs*, never a single number. Two scores whose CIs overlap are probably not really different.
]

#pagebreak()

// ============================================================
// PART II
// ============================================================
= Part II --- The Architectures, Explained Simply

All four models below do the same job --- image in, per-pixel labels out. They differ in *how* they gather context and detail.

== U-Net --- "shrink to understand, grow back to draw"

#diag("U-Net: an encoder that shrinks, a decoder that grows, and skip connections that carry fine detail across.", {
  set text(font: "monospace", size: 8.5pt)
  block[
```
 input ─► [down] ─► [down] ─► [down] ─► bottleneck
            │         │         │
            └─────────┴─────────┘   skip connections (fine detail)
            │         │         │
 output ◄─ [ up ] ◄─ [ up ] ◄─ [ up ]
```
  ]
})

- *Encoder*: stacked convolutions + pooling, shrinking the image while building meaning.
- *Decoder*: upsampling back to full resolution.
- *Skip connections*: the signature feature --- they route high-resolution detail from each encoder level straight to the matching decoder level.

#ka[
  Simple, data-efficient, strong baseline. Small (~few million parameters) and fast. Perfect first model to get the pipeline working.
]

== DeepLabV3 / DeepLabV3+ --- "look through several magnifying glasses at once"

#diag("DeepLabV3+: a CNN backbone feeds an ASPP module (multi-scale context) and a decoder that fuses low-level detail.", {
  set text(size: 9pt)
  grid(columns: (auto, auto, auto, auto, auto), align: horizon, column-gutter: 5pt,
    nd("Image"), ar, nd("ResNet\\ backbone"), ar,
    grid(columns: (1fr,), row-gutter: 4pt,
      nd("ASPP: dilated convs\\ at rates 1,2,4 + global", fill: c-soft2),
      nd("low-level features\\ (fine edges)", fill: c-soft),
    ),
  )
  v(4pt)
  grid(columns: (1fr,), align: horizon,
    [],
    nd("Decoder fuses both → per-pixel labels", fill: rgb("#e6f0ff")),
  )
})

- *ASPP (Atrous Spatial Pyramid Pooling)*: several *dilated* convolutions in parallel at different rates, plus a whole-image pooling --- capturing small, medium and large context without losing resolution.
- *Decoder*: fuses the rich ASPP output with low-level encoder features to recover sharp boundaries.
- *DeepLabV3* = ASPP without the low-level decoder fusion; *DeepLabV3+* adds it.

#ka[
  Your reference baseline. DeepLabV3+ with a ResNet-50 backbone is 44M parameters and is the model the PlantSeg paper reports at 25.08% mIoU.
]

== SegFormer --- "every part of the image talks to every other part"

#diag("SegFormer: a hierarchical transformer encoder (MiT) at four scales, fused by a tiny MLP decoder.", {
  set text(size: 9pt)
  grid(columns: (auto, auto, auto, auto, auto), align: horizon, column-gutter: 5pt,
    nd("Image\\ patches"), ar,
    nd("Transformer blocks\\ scale 1"),
    ar, nd("… scales 2--4\\ (multi-resolution)", fill: c-soft2),
    ar, nd("MLP decoder\\ → labels", fill: rgb("#e6f0ff")),
  )
})

- *Hierarchical transformer (MiT)*: like a CNN, it produces features at several resolutions, but each block uses self-attention for global context.
- *Self-attention*: each patch weighs all other patches --- so a lesion can be judged using the whole leaf.
- *MLP decoder*: deliberately small; the encoder does the heavy lifting.
- *No positional encoding*: position is implied by the hierarchical design.

#ka[
  Your transformer arm. *MiT-B2* (~27M) is a good accuracy/compute balance; *MiT-B5* is what the paper used and is heavier.
]

== SAM and EMSAM --- "a foundation model for outlining anything"

#diag("SAM: a frozen image encoder, a prompt encoder, and a mask decoder. Adapt via small trainable modules (adapters/LoRA).", {
  set text(size: 9pt)
  grid(columns: (auto, auto, auto, auto, auto), align: horizon, column-gutter: 5pt,
    nd("Image"), ar, nd("Image encoder\\ (ViT, frozen)\\ + adapters/LoRA", fill: c-soft2),
    ar, nd("Mask decoder"), ar, nd("Masks", fill: rgb("#e6f0ff")),
  )
  v(4pt)
  grid(columns: (auto, auto, auto), align: horizon, column-gutter: 5pt,
    nd("Prompt\\ (point/box)"), ar, nd("Prompt encoder"),
  )
})

- *Image encoder (ViT)*: a large model pretrained on ~1 billion masks; kept *frozen*.
- *Prompt encoder*: encodes a hint about *which* thing to segment.
- *Mask decoder*: outputs the outline.
- *Adapters / LoRA*: small trainable modules inserted into the frozen network → cheap specialisation.

*EMSAM* (Li et al., 2025) enhances SAM for leaf disease with a local-detail module and a multi-scale global module, fusing them with attention. It was evaluated on controlled PlantVillage images --- transferring it to in-the-wild PlantSeg is itself a research question.

#ka[
  Your foundation-model arm and your best candidate for the uncertainty/OOD story. Use *ViT-B* with adapters/LoRA at reduced resolution for feasibility.
]

== The two-head model --- "one shared brain, two answers"

#diag("Two-head model: a shared encoder feeding a class head (identity) and a binary head (region).", {
  set text(size: 9pt)
  grid(columns: (auto, auto, auto, auto, auto), align: horizon, column-gutter: 5pt,
    nd("Image"), ar, nd("Shared encoder"),
    ar, grid(columns: (1fr,), row-gutter: 4pt,
      nd("Class head → background + K diseases\\ (identity, closed-set)", fill: c-soft),
      nd("Binary head → disease vs background\\ (region, name-free)", fill: c-soft2),
    ),
  )
})

- *Shared encoder*: learns general disease appearance once.
- *Class head*: answers "which disease" --- valid only for classes seen in training.
- *Binary head*: answers "is this diseased" --- *name-free*, so it transfers to unseen diseases.

#ka[
  This cleanly separates the two questions. Use the *class head* for the closed-set benchmark, the *binary head* for held-out-group generalisation (see Part III).
]

== Concepts worth naming

- *Encoder / backbone*: the feature extractor (ResNet, MiT, ViT, ConvNeXt).
- *Decoder / head*: turns features into per-pixel class scores.
- *PEFT (parameter-efficient fine-tuning)*: training only a small number of added parameters (adapters, LoRA) while the backbone stays frozen.
- *LoRA*: inserts low-rank matrices into existing layers --- a few trainable parameters that approximate a full fine-tune.
- *Logits → softmax*: raw scores → probabilities that sum to 1 across classes.
- *Checkpoint*: a saved model state you can resume from or evaluate.

#pagebreak()

// ============================================================
// PART III
// ============================================================
= Part III --- The PlantSeg Problem and Evaluation Methodology

== Dataset facts

PlantSeg (Wei et al., 2026) is the first large-scale *in-the-wild* plant-disease segmentation benchmark.

#table(columns: (auto, auto), stroke: 0.4pt + c-line, inset: 6pt,
  table.header([*Property*], [*Value*]),
  [Images], [7,774],
  [Train / Val / Test], [5,367 / 846 / 1,561],
  [Host plants (crops)], [34],
  [Diseases], [115],
  [Crop--disease combinations], [115 (each disease belongs to exactly one crop)],
  [Mask labels], [grayscale, 0--114 (=115 classes incl. background)],
  [Metadata fields], [`Name`, `Plant`, `Disease`, `Resolution`, `Label file`, `Mask ratio`, `URL`, `License`, `Split`],
  [Licence], [CC BY-NC 4.0],
)

*Mask ratio* is the ground-truth proxy severity: diseased pixels ÷ total pixels. Overall distribution: median 0.139, mean 0.214; 21% of images have less than 5% diseased area; 11% have more than 50%.

== The crop--disease structure and why it matters

Verified: *0 of 115 diseases appear on more than one crop.* Every disease is crop-specific.

#warn[
  Because a disease exists on only one crop, holding out a crop automatically holds out all its diseases. You therefore *cannot* separate "new crop" from "new disease" in a crop-held-out experiment --- they are *confounded*.
]

Two clean, distinguishable experiments:

- *Leave-crop-out*: new crop **and** new disease together → informative but confounded.
- *Leave-disease-out (within a known crop)*: only the disease is new → clean, not confounded.

== Confounding, folds and CIs (plain language)

*Confounded* = two things change at the same time, so you cannot tell which caused the result. (You start exercising *and* sleeping better; you feel healthier --- which caused it? Both changed.)

*Fold* = one round of the experiment in which a particular chunk is held out. Rotating which chunk is held out, and repeating, gives several test scores instead of one. Averaging them is more trustworthy than a single split.

== The grouped protocol: leave-one-domain-out (LOCO)

Our grouped evaluation *is* the standard protocol of the domain-generalisation literature --- *leave-one-domain-out cross-validation* (DomainBed; WILDS). Here each *crop* is one domain:

#diag("Leave-one-crop-out (LOCO): every crop takes one turn as the held-out domain.", {
  set text(size: 9pt)
  table(columns: (auto, 1fr, 1fr), inset: 5pt, stroke: none,
    table.header([], [*Trains on*], [*Tested on (held out)*]),
    [Fold c = 1], [all crops except 1], [*Crop 1*],
    [Fold c = 2], [all crops except 2], [*Crop 2*],
    [ … ], [ … ], [ … ],
    [Fold c = 14], [all crops except 14], [*Crop 14*],
  )
})

- *14 folds = 14 independent domain estimates* → a meaningful mean ± SD and real significance testing; the conclusion no longer depends on how crops were bundled into groups.
- *Compute fallback*: 4--6 grouped folds (several crops held out together) --- fewer independent estimates, and it must be declared as a limitation. (Edition 1 used 3 grouped folds; that was its main weakness, corrected here.)
- *Cross-fold metric rule*: every fold trains on a *different class set*, so per-fold mIoU is *not* comparable across folds. The cross-fold comparable metrics are *binary-foreground Dice/IoU* and *severity MAE/R²*; closed-set mIoU is reported only on the standard split.

Reporting: *mean ± SD across folds*, *bootstrap CIs* on each score, the *worst crop* (not only the average), and the *generalisation gap* = in-domain score − held-out score. A method that raises in-domain scores but widens the gap is worse for generalisation.

== The model-selection rule (critical)

#warn[
  Never choose checkpoints, early-stopping points or hyperparameters using the held-out crop. Selecting on the test domain is *oracle model selection* --- it silently inflates generalisation numbers and is the most common methodological flaw in domain-generalisation studies (DomainBed).
]

- Every fold carves its own *validation set out of the training crops only* (e.g. 10% of training-crop images, stratified by crop and severity).
- Checkpoint selection and early stopping use *only* that set.
- The held-out crop is touched *exactly once*, for the final number.
- Tune hyperparameters once (on one pilot fold's training-domain validation), then freeze them for all folds.

== Preventing data leakage

PlantSeg is web-scraped, so *near-duplicates* (the same photo at a different size, or two shots of the same plant) can straddle train and test and inflate results. Random and grouped splits do *not* protect against this automatically.

- *Perceptual-hash (pHash) every image*; cluster near-duplicates; keep each cluster entirely on one side of every split.
- Record the *URL domain* of every image; treat a shared URL domain as a grouping signal to audit.
- Keep the official PlantSeg split untouched (benchmark comparability), but *audit and report* the duplicate rate inside it.

== Duplicate handling (verified dataset quality)

PlantSeg is web-scraped and, as verified here, it **reuses the same photograph under several crop--disease labels** with different masks. Deduplication therefore follows an explicit, frozen rule. Evidence: `artifacts/dedup/duplicate_candidates.txt` and `contact_sheet_page*.png`.

*Criteria (exact):*

+ *Candidate* --- two images whose 64-bit dHash is identical (Hamming distance 0). dHash = grayscale, resize to 9×8, 64 horizontal-gradient bits. Distance 0 only, so clusters cannot chain.
+ *Confirmed same photo* --- **every pair** in the candidate group has native-resolution grayscale pixel MAD ≤ 1.0 (0--255 scale); the second image is resized to the first if the dimensions differ. This is an order-independent *diameter* test.
+ *Cluster* --- the confirmed group.
+ *Label* --- a cluster is *single-label* if all copies share the same (crop, disease); otherwise *multi-label*.

*Treatment:*

#table(columns: (auto, 1fr), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Cluster*], [*Action*]),
  [single-label], [keep 1 representative, drop *k−1*],
  [multi-label, same crop], [keep 1 representative, drop *k−1* (the crop label is correct)],
  [multi-label, cross crop], [drop *every* member (the crop label is unknowable)],
  [not confirmed], [keep every member (a genuinely different photo)],
)

The representative is the copy in the official Training split if present, else Validation, else Test; ties break on ascending filename. Because the surviving label is unambiguous in the first two rows, this choice only decides *which split the image lands in* --- never its crop/disease label.

#warn[
  dHash alone is *not* a duplicate test. Measured: 479 identical-dHash groups, of which only *254* are the same photo; *225* are genuinely different images (pixel MAD up to 21.5). A dHash-only rule would have deleted 292 real images.
]

*Result:* 328 images removed (7,446 remain) --- 160 single-label, 45 same-crop multi-label, 123 cross-crop multi-label. Of the removed images, *157 straddled the official train/val/test boundary* and 123 crossed crops, so deduplication also removes the official split's duplicate leakage.

== Handling unseen disease identities

In held-out groups the disease *name* is unknown to the model. Separate the two questions:

#table(columns: (auto, auto, auto), stroke: 0.4pt + c-line, inset: 6pt,
  table.header([*Question*], [*Needs name?*], [*Evaluable on unseen?*]),
  [Where is the disease? (region)], [No], [*Yes*],
  [Which disease is it? (identity)], [Yes], [Not closed-set → open-set],
)

- *Region*: collapse output to `disease = any class except background`; compare to the ground-truth binary mask → Dice/IoU and severity MAE/R². Names are irrelevant.
- *Identity*: an unseen class is an *open-set* problem → handle with the uncertainty mechanism (RQ4); held-out groups give a ready-made out-of-distribution test set.

#ka[
  Severity needs only the *region*, so RQ1/RQ2 are fully answerable on unseen groups; identity is handled by referral (RQ4).
]

== Controls and calibrated expectations

*Controls* are cheap extra runs that make the generalisation claims credible:

- *Shuffled-split control*: same data, same model, but a *random* (non-grouped) split. It should score far higher than LOCO; the difference quantifies how much of a random-split benchmark score is crop/disease *memorisation* rather than disease understanding.
- *In-domain oracle*: a model that also trains on the held-out crop, bounding the achievable score and making the LOCO gap interpretable ("of the 20 Dice points available in-domain, the grouped model recovers 12"). Because the oracle split's train/val are identical to the standard split's, the control needs *no training*: it is the in-domain checkpoint re-scored on each crop's test portion, and it is computed for *all 14 crops* by `scripts/12_oracle.py`.

*Calibrated expectations:*

- The DomainBed benchmark's headline finding is that *most domain-generalisation tricks do not consistently beat plain training* (ERM). Our A0 rung *is* ERM.
- Expect small, inconsistent augmentation gains. The robust thesis contribution is the *evaluation protocol* plus the *failure analysis* --- where and why severity degrades under shift --- not a new state-of-the-art method.
- Report *consistency across folds* ("A2 improved foreground Dice in 11 of 14 crops"), not just the average; a mean gain of +1.0 driven by two crops is noise.

== Subset selection methodology

#callout("Frozen criteria (pre-registered)", [
  *Duplicate handling first* --- exact-duplicate photos are collapsed *before* the floor is applied (criteria in the duplicate-handling section). This removes *328 images* and leaves *7,446* of 7,774.\
  *Class floor* --- a disease is a training class only if it has ≥50 images in its crop, counted after deduplication. Globally this gives *58 classes* (+ background = a *59-class head*).\
  *Crop floor (LOCO)* --- a crop is a usable held-out domain if it has ≥2 diseases with ≥50 images. This gives *14 crops* (5,552 images) and a fixed 59-class head in every fold; the smallest held-out crop test set is 136 images.\
  *Split inventory* --- 87 frozen split files: 1 standard, 14 LOCO, 58 leave-disease-out, 14 oracle. Each is hashed in `artifacts/preregistration.json`, so the study is pre-registered.\
  *Reading of the floor* --- this is a *minimum-viability* floor, not a precision guarantee: 37 of the 58 classes have only 50--99 images, so per-class CIs are wide and per-class mIoU is *secondary* to the binary-foreground and severity metrics. Sub-50 diseases in the LOCO crops (339 images) are excluded from training supervision, but a held-out crop's *test* set still uses *all* its images (name-free metrics).
])

#callout("What 'representative' must mean", [
  Two goals: *representativeness* (subset marginals ≈ population marginals) and *coverage/diversity* (no blind spots in appearance/scale/shape). A strong subset achieves both and *verifies* them.
])

Stratification axes:

#table(columns: (auto, auto, auto), stroke: 0.4pt + c-line, inset: 6pt,
  table.header([*Axis*], [*Source*], [*Why*]),
  [Crop / Disease], [metadata], [domain shift; label strata],
  [Severity (mask ratio)], [metadata], [RQ2 target],
  [Aspect class], [image dims], [framing],
  [Scale (log long-edge)], [image dims], [apparent zoom],
  [Lesion count / fragmentation], [mask geometry], [fragmented-lesion failure],
  [Solidity (area / hull)], [mask geometry], [irregular-shape failure],
  [Edge proximity], [mask geometry], [leaf-edge failure],
  [Largest-lesion area], [mask geometry], [small-lesion-in-high-res failure],
)

#warn[
  Resolution is *not* a good stratification category: there are 3,895 distinct (W,H) pairs for 7,774 images (the most common covers only 1.9%). Treat scale as a continuous covariate, not buckets.
]

Selection recipe:

+ Keep disease strata above a minimum support floor (roughly sized with the classic sample-size formula --- for the CIs you actually report, bootstrap; see Section 2.8).
+ Partition by crop (and aspect), then bin on severity quantiles.
+ *Training sets only*: diversify within each stratum in a pretrained embedding space (DINOv2/CLIP, k-center / farthest-point) → coverage of unusual appearances.
+ *Evaluation sets (val/test) use proportional (probability) sampling instead* --- diversity-maximising evaluation would score the model on atypical images and bias the estimates.
+ Apply an optional cap/floor per class so a large crop does not dominate.
+ Freeze with a seed; save the manifest; log the rule.

Verify and report: total-variation / KL distance per axis, chi-square on categoricals, embedding MMD or cluster-coverage, and a sensitivity analysis with a second subset.

== The measurement model: pipeline

#diag("End-to-end pipeline: image → segmentation model → per-pixel labels → diseased mask → mask-ratio severity → validation.", {
  set text(size: 9pt)
  grid(columns: (auto, auto, auto, auto, auto, auto, auto), align: horizon, column-gutter: 4pt,
    nd("Image"), ar, nd("Seg.\\ model"), ar, nd("Per-pixel\\ labels"), ar,
    nd("Diseased\\ mask"), ar, nd("Severity\\ S = Ad/Aimg", fill: rgb("#e6f0ff")),
  )
})

#pagebreak()

// ============================================================
// PART IV
// ============================================================
= Part IV --- Implementation Playbook

== Framework choice

Use a *single custom PyTorch pipeline on `segmentation_models_pytorch` (smp)*. It provides U-Net, DeepLabV3+, and SegFormer from one API with ImageNet encoders, and lets you control the head, loss, splits and metrics directly. This avoids fighting mmsegmentation's config system for a custom task.

```python
import segmentation_models_pytorch as smp
model = smp.create_model("deeplabv3plus", encoder_name="resnet50",
                         encoder_weights="imagenet", classes=K + 1)
```

#ka[
  `classes = K + 1` is the architecture change. `encoder_weights="imagenet"` loads pretrained weights and *automatically ignores* the old classifier mismatch.
]

== Environment setup

Local Mac (evaluation, export, light training) and cloud GPU (heavy training) both work from the same commands.

```bash
make venv          # uv venv --python 3.11 .venv, then install the dev + torch deps
make test          # the full test suite
```

On a rented GPU pod one script does the whole setup --- checks the GPU, installs `uv`, builds the venv, verifies CUDA is visible to torch, records the environment, checks the dataset, verifies the frozen pre-registration hashes, and runs the tests:

```bash
bash scripts/cloud/bootstrap.sh
```

*The environment is recorded, not assumed.* Bootstrap writes `artifacts/environment.lock` --- Python, torch, CUDA, GPU, driver and every pinned dependency --- and installs *from* that lock on later runs, provided it was generated on the same operating system. A pod restarted halfway through the matrix therefore cannot silently resolve a newer torch and make the early runs incomparable with the later ones; `REFRESH_LOCK=1` re-resolves deliberately. Each run additionally records the essentials in `runs/<id>/env.json`.

Cloud notes: ensure a CUDA build of PyTorch (bootstrap verifies this and fails loudly if not, with `TORCH_INDEX` as the override). Keep the dataset on the pod's persistent volume and unpack it to fast local disk.

== Finalising the dataset --- the manifest

Do *not* move or copy images. Produce one *manifest* file that every script reads.

```csv
image_path,mask_path,plant,disease,class_id,severity,fold,split,source_res
images/train/apple_black_rot_1.jpg,annotations/train/apple_black_rot_1.png,Apple,apple black rot,3,0.0404,0,train,640x480
```

- *class_id*: remap original mask labels (0--114) to your selected classes via `class_map.json`; 0 = background.
- *severity*: the ground-truth mask ratio from `Metadata.csv`.
- *fold*, *split*: standard train/val/test and the cross-group folds.
- *source_res*: for the scale covariate.

```json
// class_map.json  (original label -> new class id, or ignore)
{ "keep": {"0": 0, "12": 1, "45": 2}, "default": 255 }
```

Changing the subset or the classes = regenerate the manifest; no model code changes.

#callout("Data contract (implemented and tested)", [
  *One mask, two meanings.* The dataset returns the *raw* label map (0--115). Training remaps it through the class-map lookup, so unselected diseases become the ignore sentinel *255* --- never background. Evaluation keeps the raw map for the name-free foreground and severity metrics, and uses the remapped map for closed-set IoU. This is what stops a rare disease being silently learned as background.\
  *Masks are resized with NEAREST* (images bilinear), and normalisation comes from `smp.encoders.get_preprocessing_params`, so it can never silently mismatch the pretrained weights.\
  *Loss weights come from per-pixel class frequencies*, not per-image counts --- otherwise the background class would receive weight 0 and never be learned.\
  *Augmentation rungs A0--A3 are implemented* (A0 none, A1 geometric, A2 photometric, A3 strong + cutout); A4 (object-level) and A5 (generative) raise an explicit "not implemented" error until their milestone.
])

== The training loop (skeleton)

```python
for images, masks in loader:
    images, masks = images.to(dev), masks.to(dev)
    with autocast(dtype=torch.float16):     # AMP
        logits = model(images)
        loss = criterion(logits, masks)      # ce_dice: capped weighted CE + Dice
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
    scheduler.step()                         # ensure scheduler end == total iters
```

Config-driven: one YAML per experiment (`configs/E1.yaml`) with model, encoder, classes, split, augmentation, loss, `max_iters`, seed. Every run writes a metrics JSON → tables auto-generate from JSONs.

== Changing architectures before training

```python
# U-Net (cheap baseline)
smp.create_model("unet", encoder_name="resnet34", encoder_weights="imagenet", classes=K+1)

# DeepLabV3+ (reference baseline)
smp.create_model("deeplabv3plus", encoder_name="resnet50", encoder_weights="imagenet", classes=K+1)

# SegFormer (transformer arm)
smp.create_model("segformer", encoder_name="mit_b2", encoder_weights="imagenet", classes=K+1)
```

Two-head variant (conceptual):

```python
class TwoHead(nn.Module):
    def __init__(self, base, K):
        super().__init__()
        self.encoder = base.encoder
        self.class_head = base.segmentation_head       # K+1 logits
        self.binary_head = nn.Conv2d(dec_ch, 1, 1)      # disease vs background
    def forward(self, x):
        f = self.encoder(x)
        return self.class_head(f), self.binary_head(f)
```

== Evaluation and severity

For each set of predictions compute:

- *Closed-set*: per-class IoU/Dice and mIoU on *seen* classes.
- *Region (name-free)*: binary Dice/IoU on seen **and** held-out groups (collapse to `pred != background`).
- *Severity*: MAE and R² between predicted and ground-truth mask ratios.
- *Stratified*: repeat by severity decile, lesion-size bin, crop and disease.

```python
pred_bin = (logits.argmax(1) != 0)          # any disease class
gt_bin   = (mask != 0)
severity_hat = pred_bin.mean()               # Ad / Aimg
```

#warn[
  Severity is *proxy-vs-proxy* (predicted mask ratio vs ground-truth mask ratio), and it is *framing-dependent* (image-relative). Stratify by crop/scale and report per-group N with CIs; do not over-interpret pooled MAE.
]

== Uncertainty and referral (RQ4)

- *MC-dropout*: keep dropout on at inference, run T forward passes, measure predictive variance.
- *Deep ensemble*: train 3 seeds of the best model; disagreement = uncertainty.
- *Scores*: max-softmax, entropy, or disagreement.
- *OOD ground truth*: held-out groups are the unseen positives; seen-group images are negatives → report *AUROC* and the *precision/recall* of the referral.

== Export and Mac inference

Train on the GPU; do inference and evaluation locally:

+ Export the trained model to *ONNX* (portable) or *CoreML* (fast on Apple Silicon).
+ Run inference on the MacBook (MPS) over the test set; recompute metrics to confirm parity.
+ Keep the export script in the repo so results are reproducible off-cloud.

#pagebreak()

// ============================================================
// PART V
// ============================================================
= Part V --- Experiment Matrix and Compute

== Matrix

#tbl(columns: (auto, auto, auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 4pt,
  table.header([*ID*], [*Model*], [*Split*], [*Aug*], [*Transfer*], [*Runs*], [*Priority*]),
  [E1--E3], [U-Net / DLv3+ / SegFormer], [standard], [A2], [T1], [3], [must],
  [E12], [ConvNeXt-B + DLv3+ head], [standard], [A2], [T1], [1], [must (paper alignment)],
  [E13], [ConvNeXt-B + DLv3+ head], [LOCO: 6-fold subset + 3 rescue folds], [A2], [T1], [9], [must (paper alignment)],
  [E4], [DeepLabV3+], [LOCO-14], [A2], [T1], [14], [must],
  [E4c], [DeepLabV3+], [oracle (eval-only) + shuffled control], [A2], [T1], [4], [must (control)],
  [E4d], [DeepLabV3+], [leave-disease-out], [A2], [T1], [58], [high],
  [E5], [DeepLabV3+], [LOCO subset (6)], [A0], [T1], [6], [must],
  [E5s], [DeepLabV3+], [LOCO seed folds], [A0/A2], [T1], [56], [high],
  [E6], [DeepLabV3+], [LOCO subset (6)], [A5], [T1], [6], [high, pending],
  [E7--E8], [DeepLabV3+], [standard], [A2], [T0, T2], [2], [high],
  [E9], [DLv3+ + MC-dropout], [E4 checkpoints], [A2], [T1], [0], [must (RQ4)],
  [E10], [SegFormer], [LOCO-14], [A0/A2], [T1], [20], [medium],
  [E11], [SAM-B + LoRA], [standard], [A2], [T1], [1], [high (Obj. 3), pending],
)

#ka[
  E9 adds *zero* training runs: MC-dropout and ensemble scoring are applied to the checkpoints E4 already produced. The *Runs* column sums to 180.
]

#callout("Architecture alignment (reviewed against the proposal and the quoted papers)", [
  The proposal's Objective 3 names four architectures --- U-Net, DeepLabV3+, SegFormer and *a SAM-based model* --- and the plan contains exactly those (E1, E2, E3, E11). Two additions came out of checking that set against the quoted papers.\
  *E12--E13 add the paper's best architecture family.* The PlantSeg paper's own benchmark reports its best models at 46.24% mIoU (ConvNeXt-L) and 40.69% (ConvNeXt-B), against *25.08%* for the DeepLabV3+ this study uses as its primary arm. Testing cross-crop generalisation only on the weaker model would invite the question of whether the conclusion is architecture-specific. The ConvNeXt-B backbone is therefore added with the head held identical to the primary arm, so the *backbone* is the only variable --- a controlled comparison rather than a head swap. E13 was extended from the 6-fold subset to 9 folds, adding the three crops whose severity R2 was negative on the primary arm (Wheat, Zucchini, Garlic), so the comparison can distinguish *rescuing a failure* from *lifting a fold that already worked*.\
  *E11 is committed, not optional.* It is a proposal objective and the RQ4 workhorse, so it is a committed deliverable in *recommended* rather than an optional extra in the top tier. It sits outside *core* only to de-risk the minimum viable study: it costs little to run (~8 T4-h), but it is the largest remaining implementation job, since `smp` has no SAM. If it cannot be implemented in time, the fallback is to declare the SAM arm as future work --- a declared limitation, not a silent omission.\
  *Deliberately not added:* PSPNet, Swin, CCNet, BEiT, SAN and SegNeXt all appear in the paper's benchmark but not in the proposal's scope.
])

#warn[
  Every fold run selects its checkpoint on a *training-domain validation set only* (Section 4.5) --- never on the held-out crop.
]

The key comparison (A0 vs A2) is repeated with 3 seeds on a subset of folds; significance is tested with a *paired bootstrap across folds*, and gains are reported as "improved in X of 14 crops", not only as a mean.

== Augmentation ladder

#table(columns: (auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Rung*], [*Condition*], [*Tests*]),
  [A0], [None (resize only)], [baseline],
  [A1], [Geometric (flip/rotate/scale/crop)], [pose/framing invariance],
  [A2], [A1 + photometric (colour/brightness/blur/noise)], [acquisition invariance],
  [A3], [Strong policy (RandAugment / AugSeg)], [learned policy],
  [A4], [A2 + Copy-Paste / CutMix], [small/fragmented lesions],
  [A5], [A2 + generative (LeafGAN-style)], [synthetic appearance],
)

== Transfer-learning ladder

#table(columns: (auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Rung*], [*Condition*]),
  [T0], [Random init (scratch)],
  [T1], [ImageNet-pretrained encoder],
  [T2], [In-domain pretraining (PlantDoc / PlantVillage)],
)

#ka[
  Vary *only one factor at a time*; keep `max_iters`, optimizer, lr, batch and the fold definitions identical across conditions so the comparison is compute-matched and unconfounded.
]

== Compute and cost

The matrix is *generated*, not hand-written. `src/plantseg_xfer/experiments.py` is the single source of truth; `make configs` materialises one YAML per run into `configs/generated/`; `make plan` prints the budget. Tiers are cumulative, so each row includes the ones above it.

#tbl(columns: (auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Tier*], [*Runs*], [*T4-hours*], [*H100-hours*], [*USD*]),
  [core], [52], [293], [37], [102],
  [recommended], [71], [362], [45], [126],
  [full], [180], [877], [110], [306],
)

A *T4-hour* is a hardware-independent compute unit: one run at `max_iters=20000`, 512², batch 8, AMP. The USD column assumes 8 T4-hours per H100-hour at USD 2.79 per H100-hour (H100 PCIe on RunPod was 1.99--2.89 USD/hour in Sept 2026) and is meant to be overridden (`--usd-per-h100`) rather than trusted. Twelve plan entries are *pending*: nine not-yet-implemented (A5 generative augmentation, T2 in-domain pretraining, SAM+LoRA, and the shuffled control split) plus three *evaluation-only* oracle entries, which are scored by re-running the in-domain checkpoint rather than trained (see Part VII). They are listed in the plan rather than quietly dropped, so the gap is visible.

#callout("What is measured vs. what is assumed (audited 2026-10-01)", [
  The tier table above rests on per-run constants that are *planning priors*, not measurements. `scripts/08_measure.py` was built to keep them honest, and it measures the trainer's own step function. What it established:\
  *FLOPs per forward image, counted exactly by torch:* U-Net 66.9, DeepLabV3+ 73.6, SegFormer 50.6, ConvNeXt-B 208.9 GFLOPs. SegFormer is the *cheapest* in raw compute, so its larger constant is the least trustworthy number in the model; ConvNeXt-B is the dearest, at 2.84x the primary arm.\
  *ConvNeXt-B (E12--E13) is a cloud-only arm.* It runs on CUDA, but on the Mac it measured *164 s/iter* against DeepLabV3+'s 1.4 --- roughly a hundredfold penalty, an MPS kernel-path problem with ConvNeXt's depthwise convolutions and layer norm, not something a smaller batch fixes. The UPerNet-head variant cannot run on MPS at all. Local inference and export therefore cover the primary arm; the ConvNeXt arm is benchmarked in the cloud. This is why the head was chosen to match the primary arm rather than mmseg's usual UPerNet pairing.
  *Checkpoints (measured):* best 93--102 MB for the primary arm (weights only), but 353 MB for ConvNeXt-B (89M parameters); last 280--306 MB (with optimiser state). Core is about 17 GB of checkpoints, Full about 66 GB.\
  *Data loading is not the bottleneck:* 3.7 ms per image for A2 with 8 workers (0.03 s per batch) against 1.4 s/iter of compute; evaluation adds only about 2% to a run, and the one-time startup (class weights) is 28 s.\
  *The MacBook is not a benchmark:* a fanless Air throttles -- SegFormer measured 10.5 and then 4.0 s/iter in two consecutive runs. CUDA numbers must be measured on the pod, not inferred from the Mac.
])

Before committing to a tier, measure instead of assuming:

```bash
uv run python scripts/08_measure.py --usd-per-hour 0.34   # on the pod, ~3 minutes
```

It times the production training step (autocast, the AMP scaler, gradient clipping), measures the loading rate and the startup cost, counts FLOPs exactly, and then projects each tier's total hours and cost *on that GPU*. Every finished run also records its actual `seconds`, so `make report` compares estimate against reality as the tier progresses -- estimate and measurement can never quietly drift apart.

#callout("Cloud execution (RunPod and similar)", [
  Training runs on a rented GPU pod; inference, evaluation and ONNX/CoreML export stay on the Mac. The same code, configs and frozen artefacts are used in both places --- only the torch wheel differs, so a checkpoint trained on a pod evaluates unchanged on the laptop.\
  `scripts/cloud/bootstrap.sh` prepares a fresh pod: installs `uv`, builds the venv, checks that torch can see CUDA, checks the dataset is present and complete, verifies the pre-registration hashes, and runs the test suite. `scripts/cloud/run_matrix.sh core` then runs a tier.\
  *Resume is the interruption story.* `status.json` is rewritten after every evaluation, `ckpt_last.pt` every `checkpoint_every` iterations, and `--resume` restores the model, the optimiser and the AMP scaler. Because the learning-rate schedule is a pure function of the iteration count, the learning rate is correct immediately after a resume --- there is no schedule-drift failure mode. Recovery is therefore: start a new pod, run the same command.\
  *Storage: use a network volume, not a Global Volume.* A Global Volume charges per-request fees on every read and write (about USD 6 in a single day of checkpoint writes in this project); a network volume is about USD 0.07/GB/month with no request fees and NVMe throughput. Keep the dataset and `runs/` on the volume --- it survives pod termination --- while the container disk (venv, package caches) is rebuilt on each new pod.\
  The step-by-step guide, hardware comparison, cost breakdown, results-retrieval commands and troubleshooting table live in `docs/cloud.md`.
])

#pagebreak()

// ============================================================
// PART VI
// ============================================================
= Part VI --- Troubleshooting and Thesis Writing

== Common problems

#table(columns: (auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Symptom*], [*Cause and fix*]),
  ["model and loaded state dict do not match ... fc.weight"], [Benign. The ImageNet classifier head is replaced by your $K+1$ segmentation head; those tensors are correctly ignored.],
  [LR stays near its initial value], [Structurally impossible now: the schedule end *is* `optim.max_iters`, and `--resume` restores the iteration count. If the LR still looks wrong, check `optim.sched.warmup_iters`.],
  [FileNotFoundError for images], [`data_root` / cwd wrong. Use an absolute path or a manifest with full paths.],
  [CUDA out of memory], [Rent a larger-memory GPU. Do *not* change `batch_size` or `image_size` for recorded runs --- it breaks compute-matching.],
  [Pod disconnects or is preempted], [Re-run `scripts/cloud/run_matrix.sh <tier>`: finished runs are skipped, interrupted ones resume from `ckpt_last.pt`.],
  [`FAIL: N changed ... frozen`], [The frozen inputs differ from the pre-registration record. Investigate before training --- this is the check working as intended.],
  [Weights re-download on every pod], [The HuggingFace/torch cache is on the container disk. `bootstrap.sh` writes `.cloud_env` putting `HF_HOME`/`TORCH_HOME` on the persistent volume.],
  [Import errors for mmcv], [mmcv needs wheels matching the torch/CUDA build; prefer smp + vanilla PyTorch to avoid this.],
)

== Mapping research questions to experiments

#table(columns: (auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*RQ*], [*Answered by*], [*Primary metric*]),
  [RQ1 Seg. accuracy], [E1--E3, E10], [Dice / mIoU per class + CIs],
  [RQ2 Severity reliability], [E1--E4, stratified], [MAE / R² by crop/disease],
  [RQ3 Generalisation], [E4--E8, E10, E4c], [generalisation gap; worst-crop; ladder comparisons],
  [RQ4 Uncertainty/referral], [E9], [AUROC; precision/recall; failure analysis],
)

== Thesis structure

+ *Introduction*: problem, motivation, gap (from the proposal).
+ *Literature review*: segmentation in field conditions, severity estimation, generalisation, uncertainty.
+ *Methodology*: dataset, subset selection, task definition, architectures, LOCO folds, the model-selection rule, leakage control, metrics, uncertainty.
+ *Results*: per-RQ tables/figures; always with CIs and per-group breakdowns.
+ *Discussion*: what generalises, what fails and why; link to lesion geometry and framing.
+ *Limitations*: task vs paper's 115-class benchmark; proxy-vs-proxy severity; confounded crop-out; lighting has no ground-truth label.
+ *Conclusion & future work*.
+ *Appendices*: manifest, class map, configs, commands, reproducibility checklist.

== How to phrase contributions and limitations

- *Contribution*: "We replace random-split benchmarking with the standard *leave-one-domain-out protocol* (with training-domain model selection), and quantify where segmentation-based severity degrades under crop/disease shift."
- *Limitation (task)*: "Our subset uses $K$ classes; the paper's Table 3 is 115 classes on all 34 crops. We compare relative trends, not absolute head-to-head numbers."
- *Limitation (architecture variants)*: "Our arms are lighter than the paper's: `smp`'s DeepLabV3+ with ResNet-50 is 26.7M parameters against the paper's 44M, and we use SegFormer MiT-B2 (24.7M) rather than MiT-B5 (85M). We therefore do not claim to reproduce the paper's absolute mIoU --- only to compare trends under one matched protocol."
- *Note (U-Net is not a paper baseline)*: "U-Net does not appear in the PlantSeg benchmark; it is included as a simple feasibility baseline (Ronneberger et al., 2015; also used as a baseline by Divyanth et al., 2023 and Zhao et al., 2025) and is not comparable to any row of the paper's Table 3."
- *Limitation (severity)*: "Severity is an image-relative proxy validated against the dataset's own mask ratio (proxy-vs-proxy), not an agronomic score."
- *Limitation (confounding)*: "Because each disease exists on one crop, crop-held-out evaluation confounds crop and disease; within-crop disease hold-out isolates the disease effect."
- *Limitation (lighting)*: "PlantSeg provides no illumination label; brightness statistics are a weak proxy and are reported as exploratory."
- *Limitation (protocol fallback, if used)*: "Compute constraints limited the grouped protocol to k grouped folds rather than full leave-one-crop-out; domain-shift estimates are correspondingly less stable."

#ka[
  A strong thesis is honest about scope. Precise limitations *strengthen* the work --- they show you understand what your claims do and do not support.
]

== Reproducibility checklist

- [ ] *Pre-registration frozen before the first run*: subset, fold lists, conditions, metrics, seeds, analysis plan.
- [ ] Manifest + `class_map.json` versioned.
- [ ] Every split's exact image IDs saved to disk.
- [ ] Near-duplicate (pHash) clusters kept intact within splits; duplicate rate reported.
- [ ] Fold runs select checkpoints on training-domain validation only.
- [ ] One config per experiment; seeds recorded.
- [ ] Metrics written to JSON; tables auto-generated.
- [ ] Env pinned and recorded (`artifacts/environment.lock` + per-run `env.json`).
- [ ] Export scripts (ONNX/CoreML) present.
- [ ] README with exact run commands.

#pagebreak()

// ============================================================
// APPENDICES
// ============================================================
= Part VII --- Observed Results: Best and Worst Classes

This part records the observed results in two halves. The first is the *in-domain* study: the four standard-split runs, where training and test share the same crops. The second is the *cross-crop* study (leave-one-crop-out), which is the thesis's headline generalisation result. Every number comes from the held-out test split, scored by `scripts/09_evaluate.py` from the checkpoint chosen on the training-domain validation split --- never on test. The standard split's test set is 1,153 images; each LOCO fold has its own held-out crop, with test-set sizes from 136 to 1,080 images.

== In-domain: the four reference runs

#tbl(columns: (auto, 1fr, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Run*], [*Backbone*], [*fg Dice*], [*mIoU*], [*MAE*], [*R2*]),
  [E1],  [U-Net / ResNet-34],           [0.7379], [0.3135], [0.0756], [0.6621],
  [E2],  [DeepLabV3+ / ResNet-50],      [0.7709], [0.4048], [0.0763], [0.6476],
  [E3],  [SegFormer / MiT-B2],          [0.8084], [0.4696], [0.0657], [0.7060],
  [E12], [DeepLabV3+ / ConvNeXt-Base],  [0.8134], [0.4923], [0.0547], [0.7843],
)

All four share one recipe (A2 augmentation, T1 fine-tuning, seed 0, batch 8, 20,000 iterations, `ce_dice` loss), so the only thing that varies is the architecture. Any difference between rows is therefore attributable to the backbone, not the training setup.

== Best classes (consensus across all four runs)

Ranked by the mean per-class IoU over E1, E2, E3 and E12. Only classes with at least 5 test images are eligible.

#tbl(columns: (auto, 1fr, auto, auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 4pt,
  table.header([*Plant*], [*Disease*], [*mean IoU*], [*n train*], [*E1*], [*E2*], [*E3*], [*E12*]),
  [Banana],      [banana black leaf streak],    [*0.762*], [77],  [0.729], [0.726], [0.759], [0.835],
  [Peach],       [peach brown rot],             [*0.746*], [63],  [0.664], [0.634], [0.845], [0.842],
  [Corn],        [corn smut],                   [*0.735*], [91],  [0.609], [0.730], [0.768], [0.835],
  [Bell pepper], [bell pepper blossom end rot], [*0.696*], [53],  [0.542], [0.656], [0.812], [0.773],
  [Wheat],       [wheat loose smut],            [*0.649*], [93],  [0.533], [0.632], [0.706], [0.724],
  [Soybean],     [soybean frog eye leaf spot],  [*0.625*], [102], [0.498], [0.632], [0.654], [0.715],
  [Peach],       [peach leaf curl],             [*0.614*], [79],  [0.481], [0.570], [0.699], [0.705],
  [Apple],       [apple mosaic virus],          [*0.587*], [52],  [0.452], [0.558], [0.635], [0.703],
  [Cucumber],    [cucumber angular leaf spot],  [*0.582*], [104], [0.510], [0.545], [0.633], [0.638],
  [Soybean],     [soybean mosaic],              [*0.579*], [61],  [0.518], [0.542], [0.625], [0.630],
)

== Worst classes (consensus across all four runs)

#tbl(columns: (auto, 1fr, auto, auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 4pt,
  table.header([*Plant*], [*Disease*], [*mean IoU*], [*n train*], [*E1*], [*E2*], [*E3*], [*E12*]),
  [Ginger],   [ginger sheath blight],        [*0.098*], [34], [*0.003*], [0.121], [0.112], [0.154],
  [Tomato],   [tomato bacterial leaf spot],  [*0.117*], [64], [0.099],   [*0.032*], [0.157], [0.180],
  [Potato],   [potato early blight],         [*0.141*], [44], [0.147],   [0.125], [0.093], [0.200],
  [Zucchini], [zucchini powdery mildew],     [*0.197*], [84], [0.148],   [0.204], [0.155], [0.281],
  [Wheat],    [wheat bacterial leaf streak], [*0.231*], [53], [0.108],   [0.258], [0.274], [0.284],
  [Rice],     [rice blast],                  [*0.237*], [36], [0.067],   [0.375], [0.218], [0.288],
  [Squash],   [squash powdery mildew],       [*0.238*], [89], [0.175],   [0.160], [0.314], [0.302],
  [Zucchini], [zucchini bacterial wilt],     [*0.244*], [36], [0.104],   [0.174], [0.411], [0.286],
  [Tomato],   [tomato early blight],         [*0.253*], [97], [0.218],   [0.224], [0.289], [0.282],
  [Tomato],   [tomato septoria leaf spot],   [*0.256*], [62], [0.203],   [0.264], [0.304], [0.253],
)

== Per-run extremes

Where each architecture is best and worst, taken in isolation. Note how the *same* classes recur at the bottom.

#tbl(columns: (auto, auto, 1fr, auto, auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Run*], [*Worst*], [*Class*], [*IoU*], [*Best*], [*Class*], [*IoU*]),
  [E1],  [1], [ginger sheath blight],        [0.003], [1], [banana black leaf streak], [0.729],
  [],    [2], [soybean rust],                [0.040], [2], [peach brown rot],           [0.664],
  [],    [3], [rice blast],                  [0.067], [3], [corn smut],                 [0.609],
  [E2],  [1], [tomato bacterial leaf spot],  [0.032], [1], [corn smut],                 [0.730],
  [],    [2], [ginger sheath blight],        [0.121], [2], [banana black leaf streak],   [0.726],
  [],    [3], [potato early blight],         [0.125], [3], [bell pepper blossom end rot],[0.656],
  [E3],  [1], [potato early blight],         [0.093], [1], [peach brown rot],           [0.845],
  [],    [2], [ginger sheath blight],        [0.112], [2], [bell pepper blossom end rot],[0.812],
  [],    [3], [zucchini powdery mildew],     [0.155], [3], [corn smut],                 [0.768],
  [E12], [1], [ginger sheath blight],        [0.154], [1], [peach brown rot],           [0.842],
  [],    [2], [tomato bacterial leaf spot],  [0.180], [2], [banana black leaf streak],   [0.835],
  [],    [3], [potato early blight],         [0.200], [3], [corn smut],                 [0.835],
)

== Finding 1 --- difficulty is a property of the class, not the architecture

This is the strongest empirical result so far, and it is what makes the per-class tables worth keeping. Rank the 58 classes by IoU separately for each architecture, then correlate the rankings. Spearman rank correlation of per-class IoU:

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Pair*], [*Spearman*], [*Pair*], [*Spearman*]),
  [E1 vs E2],  [*+0.878*], [E2 vs E3],  [*+0.879*],
  [E1 vs E3],  [*+0.814*], [E2 vs E12], [*+0.889*],
  [E1 vs E12], [*+0.900*], [E3 vs E12], [*+0.880*],
)

#ka[
  A four-architecture spread of 0.31 to 0.49 mIoU, yet the *ordering* of the 58 classes is nearly identical across all four (+0.81 to +0.90). Ginger sheath blight is worst in three of the four runs; banana black leaf streak and corn smut are top-three in all four. Whatever makes a class hard is a property of the *data and the disease*, not of the network.
]

This matters for the thesis because it reframes the contribution: the bottleneck is not architectural capacity, so swapping backbones is not the lever that will fix the worst classes. The lever has to be data (more samples, better annotation), loss weighting, or augmentation.

== Finding 2 --- class size only weakly predicts difficulty

Correlation between training-set size per class and per-class IoU (Spearman):

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Run*], [*corr(n train, IoU)*], [*Run*], [*corr(n train, IoU)*]),
  [E1],  [*+0.437*], [E3],  [*+0.285*],
  [E2],  [*+0.267*], [E12], [*+0.262*],
)

Positive, but weak --- it explains roughly 7--19% of the variance (`R^2` 0.07 to 0.19). And the direction of the exceptions matters more than the trend: the worst class, ginger sheath blight, has 34 training images, but tomato early blight has 97 and still lands at 0.253; meanwhile cucumber angular leaf spot has 104 and reaches 0.582. Data volume is a factor, not the explanation.

== Finding 3 --- raw per-class MAE is not comparable across classes

This is why the severity metric is reported normalised. Raw MAE scales with how much disease a class has, so a class with almost no disease will look artificially accurate. Normalised MAE divides by the class's mean ground-truth severity (`mae_norm = MAE / mean GT`), which makes classes comparable.

#warn[
  Never rank crops or classes by raw MAE alone. Ginger's mean ground-truth severity is 0.056, so an MAE of 0.057 --- which looks excellent next to zucchini's 0.145 --- actually means the error is *as large as the signal itself* (`mae_norm` about 1.0). Always report `mae_norm` beside raw MAE.
]

== Finding 4 --- the failure mode is false positives on clean leaves

Inspecting the worst individual images rather than the worst classes reveals a distinct error type: near-clean leaves predicted as heavily diseased.

#diag("Worst individual severity errors, ConvNeXt-Base and DeepLabV3+ (ground truth vs prediction).", {
  set text(size: 9pt)
  grid(columns: (1fr, auto, auto, auto), align: horizon, column-gutter: 8pt,
    [*Image*], [*GT*], [*Pred*], [*Error*],
    [`zucchini_powdery_mildew_Bing_0010.jpg`], [0.053], [0.910], [*0.857*],
    [`maple_tar_spot_google_0085.jpg`],        [0.044], [0.872], [*0.828*],
    [`wheat_powdery_mildew_Baidu_0044.jpg`],   [0.101], [0.815], [*0.714*],
    [`cucumber_powdery_mildew_70.jpg`],        [0.053], [0.716], [*0.663*],
  )
})

These are not segmentation misses --- the model segments *something* confidently. They are cases where a small or visually ambiguous lesion region is inflated into a large predicted area. Since severity is a *ratio*, over-segmenting a nearly-clean leaf produces a severity error as large as the class's entire dynamic range. This is the single most valuable qualitative observation in the current results and belongs in the thesis discussion.

== Finding 5 --- the architecture spread is narrow, and the taxonomy explains it

The four runs span 0.31 to 0.49 mIoU --- a 0.18 spread. The PlantSeg paper reports a much wider spread across its model set. The likely reason is the pruning in the frozen protocol: our 59-class head keeps only classes with at least 50 training images, which removes the long tail of near-unsolvable classes and lets every architecture converge on a similar, data-imposed ceiling. This is a *scope* difference, not a contradiction of the paper, and it must be stated as such rather than as a like-for-like improvement.

#warn[
  Do not present our mIoU as comparable to the paper's. Ours is computed over a pruned 58-class taxonomy on a deduplicated 7,446-image subset; theirs is over the full 115-class taxonomy. The honest claim is about *ranking stability and cross-crop generalisation*, not about absolute state-of-the-art segmentation accuracy.
]

== Cross-crop generalisation: the leave-one-crop-out study

Findings 1--5 are all *in-domain*: the same crops appear in training and in test. The study's headline question is what happens when an entire crop is held out. Two backbones are compared under one frozen recipe: the primary arm (DeepLabV3+, ResNet-50) on all *14* LOCO folds (E4), and the paper's best architecture family (ConvNeXt-B, same head) on *9* folds (E13) --- the 6-fold subset plus the three crops whose severity R2 was negative on the primary arm.

Because every fold trains on a *different* class set, per-class mIoU is not comparable across folds (Part III). The cross-fold metrics are therefore *binary-foreground Dice/IoU* and the *severity* metrics MAE, `mae_norm`, R2 and bias. All numbers are scored from the checkpoint chosen on the training-domain validation split only.

== E4 --- leave-one-crop-out on the primary backbone (14 folds)

#tbl(columns: (auto, auto, auto, auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 3pt,
  table.header([*Crop*], [*n*], [*fg Dice*], [*fg IoU*], [*MAE*], [*maeN*], [*R2*], [*bias*]),
  [Apple],    [399],  [0.6609], [0.4936], [0.0678], [0.495], [0.3325],  [-0.0025],
  [Banana],   [339],  [0.5730], [0.4015], [0.1476], [0.540], [0.1690],  [-0.1330],
  [Citrus],   [414],  [0.5950], [0.4234], [0.0497], [0.524], [0.2060],  [-0.0173],
  [Coffee],   [188],  [0.7110], [0.5516], [0.0480], [0.353], [0.7574],  [-0.0283],
  [Corn],     [419],  [0.7231], [0.5663], [0.0924], [0.361], [0.5399],  [-0.0310],
  [Cucumber], [372],  [0.7397], [0.5869], [0.1379], [0.404], [0.3469],  [+0.0378],
  [Garlic],   [158],  [0.5989], [0.4274], [0.0755], [0.706], [-0.7051], [+0.0264],
  [Grape],    [391],  [0.5975], [0.4260], [0.1258], [0.547], [-0.0608], [-0.0775],
  [Peach],    [279],  [0.6847], [0.5205], [0.0779], [0.405], [0.4026],  [-0.0587],
  [Potato],   [136],  [0.7079], [0.5478], [0.0527], [0.463], [0.1148],  [+0.0207],
  [Soybean],  [469],  [0.7316], [0.5768], [0.1496], [0.392], [0.1908],  [-0.1210],
  [Tomato],   [644],  [0.6233], [0.4527], [0.0901], [0.515], [0.1415],  [-0.0075],
  [Wheat],    [1080], [0.5417], [0.3714], [0.1224], [0.661], [-0.2964], [-0.0464],
  [Zucchini], [264],  [0.6610], [0.4937], [0.2024], [0.607], [-0.3450], [+0.0755],
)

Across the 14 folds (mean ± SD): fg Dice *0.6535 ± 0.0628*, fg IoU 0.4886 ± 0.0689, MAE 0.1029 ± 0.0443, `mae_norm` 0.4981 ± 0.1058, R2 *0.1281 ± 0.3661*, bias -0.0259 ± 0.0566.

- *Detection survives; severity does not.* Foreground Dice falls from 0.771 in-domain (E2) to 0.654 under crop shift --- a gap of about 0.12. Severity R2 falls from 0.648 to 0.128 --- a gap of about 0.52, far larger relative to its range.
- *Four folds have negative R2* (worse than predicting that crop's mean severity): Garlic -0.705, Zucchini -0.345, Wheat -0.296 and Grape -0.061.
- *Ten of fourteen folds under-predict* severity on average (bias < 0), and the per-crop bias spread (-0.133 to +0.076) is comparable to the signal itself.

== E13 --- does the paper's best backbone generalise better? (ConvNeXt-B)

#tbl(columns: (auto, auto, auto, auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 3pt,
  table.header([*Crop*], [*n*], [*fg Dice*], [*fg IoU*], [*MAE*], [*maeN*], [*R2*], [*bias*]),
  [Apple],    [399],  [0.6880], [0.5244], [0.0595], [0.435], [0.4409], [-0.0210],
  [Corn],     [419],  [0.8053], [0.6741], [0.0657], [0.256], [0.7335], [-0.0045],
  [Garlic],   [158],  [0.6781], [0.5129], [0.0566], [0.529], [0.2275], [+0.0250],
  [Grape],    [391],  [0.6640], [0.4971], [0.1053], [0.458], [0.1140], [-0.0768],
  [Potato],   [136],  [0.7621], [0.6156], [0.0397], [0.349], [0.4573], [+0.0133],
  [Soybean],  [469],  [0.8200], [0.6949], [0.1026], [0.269], [0.5345], [-0.0737],
  [Tomato],   [644],  [0.6951], [0.5327], [0.0666], [0.381], [0.5385], [-0.0052],
  [Wheat],    [1080], [0.6111], [0.4400], [0.0962], [0.520], [0.0722], [-0.0806],
  [Zucchini], [264],  [0.7066], [0.5464], [0.1732], [0.520], [0.0020], [+0.0437],
)

Across the 9 folds (mean ± SD): fg Dice *0.7145 ± 0.0644*, fg IoU 0.5598 ± 0.0796, MAE 0.0851 ± 0.0378, `mae_norm` 0.4129 ± 0.0995, R2 *0.3467 ± 0.2369*, bias -0.0200 ± 0.0440.

#ka[
  *All four of the primary backbone's negative-R2 folds are rescued.* On E4, Wheat (-0.296), Zucchini (-0.345), Garlic (-0.705) and Grape (-0.061) all scored worse than predicting the crop mean. Under ConvNeXt-B every one turns positive: Wheat +0.072, Zucchini +0.002, Garlic +0.228, Grape +0.114. E13 has *no* negative-R2 fold out of 9.
]

== The generalisation gap: detection survives, severity does not

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Arm*], [*In-domain*], [*LOCO*], [*Gap*]),
  [Primary: E2 → E4],    [0.771 Dice / 0.648 R2], [0.654 Dice / 0.128 R2], [*-0.117 / -0.520*],
  [ConvNeXt: E12 → E13], [0.813 Dice / 0.784 R2], [0.715 Dice / 0.347 R2], [*-0.099 / -0.438*],
)

Two things stand out. First, the *severity* gap is far larger than the *detection* gap: under crop shift the model still finds the lesion (Dice falls about 0.1) but can no longer say how much of the leaf is affected (R2 falls 0.44--0.52). Second, the stronger backbone narrows both gaps --- but severity remains the bottleneck.

== Finding 6 --- severity bias is predicted by the precision/recall asymmetry

The sign of each fold's severity bias is almost perfectly predicted by the sign of *(recall − precision)*. A fold that over-segments (recall > precision) paints extra diseased pixels and *over*-reports severity; a fold that under-segments (precision > recall) misses diseased pixels and *under*-reports it. Across the 14 E4 folds and 9 E13 folds:

#callout("Mechanism, measured", [
  Pearson correlation between (recall − precision) and bias: *r = +0.946* over 23 folds. Sign agreement (the two quantities share a sign): *23 of 23 folds*. The folds with a positive bias --- Cucumber, Garlic, Potato and Zucchini on E4, and Garlic, Potato and Zucchini again on E13 --- are exactly those whose recall exceeds precision.
])

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Fold*], [*rec − prec*], [*bias*], [*direction*]),
  [Garlic (E13)],  [+0.143], [+0.0250], [over-segments → over-predicts],
  [Zucchini (E4)], [+0.136], [+0.0755], [over-segments → over-predicts],
  [Garlic (E4)],   [+0.133], [+0.0264], [over-segments → over-predicts],
  [Wheat (E13)],   [-0.369], [-0.0806], [under-segments → under-predicts],
  [Soybean (E4)],  [-0.286], [-0.1210], [under-segments → under-predicts],
  [Banana (E4)],   [-0.411], [-0.1330], [under-segments → under-predicts],
)

Severity is a *ratio*: the fraction of pixels called diseased. A precision/recall imbalance therefore translates directly into a bias in that ratio. The relationship is near-deterministic, so the bias is not noise --- it is a predictable consequence of *which kind* of error the model makes on that crop.

== Finding 7 --- a stronger backbone fixes the ranking, not the bias

On the 9 folds where both backbones ran, ConvNeXt improves every aggregate:

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Metric (9 shared folds)*], [*E4 (DLv3+/R50)*], [*E13 (ConvNeXt-B)*], [*Change*]),
  [fg Dice],            [0.6495], [0.7145], [*+0.065*],
  [fg IoU],             [0.4840], [0.5598], [*+0.076*],
  [MAE],                [0.1088], [0.0851], [*-0.024*],
  [`mae_norm`],         [0.5275], [0.4129], [*-0.115*],
  [R2],                 [-0.0098], [0.3467], [*+0.356*],
  [bias],               [-0.0181], [-0.0200], [*-0.002*],
  [negative-R2 folds],  [4 of 9], [0 of 9], [*--*],
)

Every fold's R2 improves, and all four negative-R2 folds (Garlic, Grape, Wheat and Zucchini) are rescued:

#tbl(columns: (auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Crop*], [*Δ fg Dice*], [*Δ R2*], [*Δ bias*]),
  [Apple],    [+0.027], [+0.108], [-0.018],
  [Corn],     [+0.082], [+0.194], [+0.027],
  [Garlic],   [+0.079], [+0.933], [-0.001],
  [Grape],    [+0.067], [+0.175], [+0.001],
  [Potato],   [+0.054], [+0.343], [-0.007],
  [Soybean],  [+0.088], [+0.344], [+0.047],
  [Tomato],   [+0.072], [+0.397], [+0.002],
  [Wheat],    [+0.069], [+0.369], [*-0.034*],
  [Zucchini], [+0.046], [+0.347], [*-0.032*],
)

But the bias does *not* systematically shrink --- on the 9 shared folds the mean is essentially unchanged (-0.018 to -0.020) --- and on Wheat it gets *worse*: R2 is rescued from -0.296 to +0.072 while the bias deepens from -0.046 to -0.081. Wheat is the most precision-dominant fold in the whole study, and ConvNeXt makes it more so --- precision rises from 0.632 to 0.847 while recall barely moves (0.474 to 0.478). The model became far more conservative, which sharpened the *ordering* while deepening the *under-report*.

#ka[
  The two failures are decoupled. *Ranking* (R2, and the correlation behind it) is a capacity problem that a stronger backbone can fix. *Directional bias* is an error-asymmetry problem that a stronger backbone need not fix, and can worsen. This is exactly why bias must be reported beside R2 --- R2 is blind to the sign of the error.
]

== Finding 8 --- the in-domain oracle separates shift from intrinsic difficulty

The LOCO result says severity fails on an unseen crop; it does not say whether the crop is *hard* or merely *unseen*. The in-domain oracle answers that: it trains on every crop (including the held-out one) and scores the same test images, so the oracle-vs-LOCO gap is the part of the failure caused by the crop being unseen. Because the oracle split's train/val are identical to the standard split's, the control needs no training --- it is the in-domain checkpoint re-scored on each crop's test portion (`scripts/12_oracle.py`, all 14 crops).

#tbl(columns: (auto, auto, auto, auto, auto), stroke: 0.4pt + c-line, inset: 4pt,
  table.header([*Crop*], [*n*], [*in-domain R2*], [*LOCO R2*], [*gap*]),
  [Apple],    [82],  [0.783],    [0.639],   [0.144],
  [Banana],   [71],  [0.773],    [0.236],   [0.536],
  [Citrus],   [82],  [0.446],    [0.402],   [0.044],
  [Coffee],   [35],  [0.863],    [0.855],   [0.007],
  [Corn],     [84],  [0.699],    [0.479],   [0.221],
  [Cucumber], [76],  [0.299],    [0.336],   [-0.037],
  [Garlic],   [31],  [0.136],    [-0.502],  [*0.638*],
  [Grape],    [74],  [*-0.118*], [-0.481],  [0.363],
  [Peach],    [59],  [0.781],    [0.603],   [0.178],
  [Potato],   [27],  [0.817],    [0.733],   [0.084],
  [Soybean],  [91],  [0.746],    [0.401],   [0.345],
  [Tomato],   [125], [0.412],    [0.243],   [0.168],
  [Wheat],    [192], [0.379],    [-0.339],  [*0.718*],
  [Zucchini], [52],  [*-0.242*], [-0.940],  [*0.698*],
)

#ka[
  Two crops are *intrinsically hard*: *Zucchini* (in-domain R2 -0.24) and *Grape* (-0.12) score at or below the "predict the crop mean" line even when the crop is in training. Their LOCO failure is not shift --- the severity signal itself is weak. *Garlic* (+0.14) and *Wheat* (+0.38) have positive in-domain ceilings and collapse only under LOCO: theirs is a genuine shift failure. The other ten crops are learnable in-domain and degrade gracefully.
]

This sharpens Finding 7. ConvNeXt's "rescue" of Zucchini (+0.002) and Grape (+0.114) merely reached a near-zero intrinsic ceiling --- capacity cannot create a signal that is not in the data. Its gains on Garlic (+0.228) and Wheat (+0.072) closed a real shift gap. The two failure modes are therefore distinct, and only one is fixable by a better backbone.

#warn[
  Grape is test-set-sensitive: its in-domain R2 is +0.25 on the in-domain baseline's train-eligible test subset but -0.12 on the full oracle test portion (n = 74). Report it with its n and a bootstrap CI rather than as a hard verdict.
]

= Appendix A --- Glossary

#tbl(columns: (auto, 1fr), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Term*], [*Meaning*]),
  [Semantic segmentation], [Classify every pixel of an image.],
  [Encoder / decoder], [Downsampling feature extractor / upsampling label producer.],
  [Receptive field], [Region of input influencing one output pixel.],
  [Skip connection], [Wiring that carries fine detail from encoder to decoder.],
  [Dilated (atrous) conv], [Filter with gaps → large context without downsampling.],
  [ASPP], [Parallel dilated convs at multiple rates (DeepLab).],
  [Self-attention], [Every patch weighs all others; global context.],
  [Transfer learning], [Reuse pretrained weights for a new task.],
  [PEFT / LoRA / adapters], [Train a few added parameters; backbone stays frozen.],
  [AMP], [Mixed-precision training.],
  [mIoU / Dice], [Region-overlap metrics.],
  [MAE / R²], [Severity error / variance-explained.],
  [CI / SD], [Confidence interval / standard deviation.],
  [AUROC], [OOD ranking quality.],
  [Fold], [One held-out round of an experiment.],
  [Confounded], [Two changes at once → cannot attribute the cause.],
  [Generalisation gap], [In-domain score − held-out score.],
  [LOCO / leave-one-domain-out], [Train on all domains but one; repeat for each; the standard DG protocol.],
  [Training-domain validation], [Validation carved from training domains only; the only legal basis for model selection.],
  [Oracle model selection], [Choosing models using the test domain; inflates results; forbidden.],
  [ERM], [Plain training (our A0 rung); the baseline any DG trick must beat.],
  [Worst-group performance], [The hardest domain's score, not the average.],
  [Bootstrap CI], [CI from resampling test images with replacement.],
  [pHash / near-duplicate], [Perceptual hash; visually similar images get similar hashes.],
  [Shuffled-split control], [Random non-grouped split; quantifies memorisation.],
  [In-domain oracle], [Model that also trains on the test crop; bounds the achievable score.],
  [Iteration / step], [One optimiser update on one batch. Training is measured in iterations so conditions can be compute-matched.],
  [Epoch], [One full pass over the training set; used for intuition only, not for the budget.],
  [Batch size], [Images processed per update. Larger is steadier but needs more memory.],
  [Learning rate (LR)], [How far each update moves the weights. Too high diverges, too low crawls.],
  [Warmup], [Iterations at the start where the LR ramps up from near zero, avoiding an unstable first steps.],
  [LR schedule], [How the LR decays over training; PolyLR and cosine both end near zero at `max_iters`.],
  [Weight decay], [Penalty on large weights (regularisation); keeps the model simpler and reduces overfitting.],
  [Gradient clipping], [Caps the update size so one bad batch cannot wreck training.],
  [AMP / mixed precision], [Train in 16-bit where safe: faster and less memory. Enabled on CUDA only.],
  [Gradient scaler], [Book-keeping that makes 16-bit training numerically safe (used with AMP).],
  [Optimiser], [The update rule. AdamW adapts a step size per parameter; SGD is simpler and often generalises well.],
  [Momentum], [Smooths SGD by keeping a running average of past gradients.],
  [Checkpoint], [Saved snapshot of weights (and optimiser state) that you can evaluate or resume from.],
  [Model selection], [Choosing which checkpoint to report. Uses the training-domain validation set only.],
  [Resume], [Continue an interrupted run from its last checkpoint.],
  [`max_iters`], [Total optimiser steps. Fixed across conditions so comparisons are compute-matched.],
  [Sampler], [How training images are drawn: plain shuffling, or class-balanced to counter imbalance.],
  [`num_workers`], [Parallel processes that load and augment images so the GPU is not waiting on disk.],
  [Confusion matrix], [Table of true class (rows) against predicted class (columns); all segmentation metrics derive from it.],
  [TP / FP / FN / TN], [True/false positives and negatives: hits, false alarms, misses, correct rejections.],
  [Precision / recall], [Of pixels called diseased, how many are (precision); of truly diseased, how many were found (recall).],
  [mAcc], [Mean per-class recall: accuracy averaged over classes rather than pixels.],
  [aAcc], [Overall pixel accuracy; misleading when background dominates.],
  [Foreground metrics], [Name-free Dice/IoU treating "any disease" as one class; valid on crops whose disease is unseen.],
  [Paired bootstrap], [Comparing two methods on the same resampled images; yields a p-value for the difference.],
  [p-value], [Probability of a difference this large if nothing were really different. Small means likely real.],
  [OOD], [Out-of-distribution: images from a domain never seen in training (here, a held-out crop).],
  [MSP], [Maximum softmax probability: a simple confidence score; low means unsure.],
  [Entropy], [Spread of the predicted probability distribution; high means unsure.],
  [MC-dropout], [Keep dropout on at test time and run several passes; disagreement between them is uncertainty.],
  [Deep ensemble], [Train several seeds and measure their disagreement; a strong, simple uncertainty signal.],
  [Calibration], [Whether stated confidence matches real accuracy (a 90%-confident model should be right 90% of the time).],
  [CUDA / MPS / CPU], [NVIDIA GPU / Apple-silicon GPU / processor. Same code, different backend.],
  [ONNX / CoreML], [Portable model formats for inference outside PyTorch; CoreML is fast on Apple silicon.],
  [In-domain vs out-of-domain], [Same crops as training vs a held-out crop; their difference is the generalisation gap.],
  [Worst-crop], [The held-out crop with the lowest score. A generalisation claim must survive it.],
  [FLOPs], [Floating-point operations: the raw arithmetic a model performs. Counting them (torch counts exactly) gives a hardware-independent measure of a model's cost.],
  [MFU / utilisation], [The share of a GPU's theoretical peak you actually achieve. Small batches waste hardware, so 5--20% is normal -- which is why FLOPs alone do not predict wall-clock.],
)

= Appendix B --- Parameter Reference

Every key you can put in a config file, in plain language. Defaults live in `configs/_base.yaml`, and an unknown key is *rejected* rather than silently ignored.

== Run

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`run.id`], [Name of the run and of its output folder `runs/<id>/`. If null it is generated from split + model + augmentation + seed.], [`null`],
  [`run.seed`], [Fixes all randomness: weight initialisation, image order, augmentation draws. The same seed and code reproduce a run. Replicates use seeds 0, 1, 2.], [`0`],
  [`run.tags`], [Free labels for grouping runs in reports.], [`[]`],
  [`run.out_dir`], [Folder that holds run directories.], [`runs`],
  [`run.device`], [`auto` picks CUDA if available, otherwise Apple MPS, otherwise CPU.], [`auto`],
)

== Data

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`data.root`], [Dataset folder. If null, uses `$PLANTSEG_ROOT` or `./plantseg`.], [`null`],
  [`data.manifest`], [The frozen image table built by `01_build_manifest.py`.], [`artifacts/manifest.csv`],
  [`data.class_map`], [The frozen label mapping (raw mask value to class id).], [`artifacts/class_map.json`],
  [`data.split.name`], [`standard` (official split), `loco` (leave-one-crop-out) or `leave_disease_out`.], [`standard`],
  [`data.split.fold`], [Which crop (or `crop::disease`) is held out. Required for `loco` and `leave_disease_out`.], [`null`],
  [`data.image_size`], [Training resolution `[height, width]`. Larger sees more detail but costs memory and time.], [`[512, 512]`],
  [`data.num_workers`], [Parallel data-loading processes. 0 is easiest to debug; 8 keeps a GPU busy.], [`4`],
  [`data.sampler`], [`shuffle` (plain) or `balanced` (draws rare classes more often).], [`shuffle`],
)

== Model

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`model.arch`], [Network family: `unet`, `deeplabv3plus` or `segformer`.], [`deeplabv3plus`],
  [`model.encoder`], [Backbone, for example `resnet34`, `resnet50` or `mit_b2`.], [`resnet50`],
  [`model.encoder_weights`], [`imagenet` loads pretrained weights; `null` trains from scratch (slower, worse, but no download).], [`imagenet`],
  [`model.classes`], [Output classes *including background*. `auto` reads it from the class map, so it can never mismatch.], [`auto`],
)

== Loss

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`loss.name`], [How error is measured: `ce`, `weighted_ce`, `focal`, `dice`, or a combination (`ce_dice`, `focal_dice`). The study uses `ce_dice`.], [`ce_dice`],
  [`loss.class_weights`], [`auto` up-weights rare classes using per-*pixel* frequencies; `none` treats all classes equally.], [`auto`],
  [`loss.class_weight_max_ratio`], [Cap on the inverse-frequency class weight, so a very rare class cannot dominate. Uncapped weights reached 465x and destabilised training; capped at 15x.], [`15.0`],
  [`loss.ignore_index`], [Sentinel meaning "do not learn from this pixel" (unselected diseases). Pinned to 255.], [`255`],
  [`loss.dice_weight`], [Weight on the region-overlap (Dice) term added to CE, to sharpen small lesions. 0 disables it.], [`0.5`],
)

== Optimiser and schedule

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`optim.name`], [`adamw` (fast, adaptive) or `sgd` (simpler, often generalises well).], [`adamw`],
  [`optim.lr`], [Base learning rate: how far each update moves the weights.], [`6e-5`],
  [`optim.weight_decay`], [Regularisation strength against large weights.], [`0.01`],
  [`optim.max_iters`], [Total optimiser steps. *The main cost lever*; held fixed across conditions so comparisons are compute-matched.], [`20000`],
  [`optim.batch_size`], [Images per update. Limited by GPU memory.], [`8`],
  [`optim.grad_clip`], [Cap on the gradient norm, so one bad batch cannot destabilise training.], [`1.0`],
  [`optim.amp`], [Mixed-precision training. Takes effect on CUDA only; ignored on MPS and CPU.], [`true`],
  [`optim.eval_every`], [How often, in iterations, to score validation and consider a new best checkpoint.], [`1000`],
  [`optim.log_every`], [How often to print progress.], [`50`],
  [`optim.checkpoint_every`], [How often to save the rolling `ckpt_last.pt`.], [`2000`],
  [`optim.sched.type`], [`poly` (polynomial decay) or `cosine`.], [`poly`],
  [`optim.sched.power`], [Steepness of the polynomial decay; 0.9 is standard.], [`0.9`],
  [`optim.sched.warmup_iters`], [Iterations spent ramping the LR up from near zero before decay begins.], [`1500`],
)

#warn[
  There is deliberately *no* `sched.end` key: the schedule always ends at `optim.max_iters`, so the "learning rate never anneals" bug cannot occur.
]

== Augmentation and evaluation

#tbl(columns: (auto, 1fr, auto), stroke: 0.4pt + c-line, inset: 5pt,
  table.header([*Key*], [*What it means*], [*Default*]),
  [`aug.rung`], [Augmentation strength: A0 none, A1 geometric, A2 photometric, A3 strong + cutout; A4 and A5 are pending.], [`A2`],
  [`eval.bootstrap_n`], [Resamples used for confidence intervals. 0 skips them (faster, for smoke tests).], [`1000`],
  [`eval.selection`], [Which set may choose the checkpoint. Pinned to the training-domain validation set.], [`training_domain_val`],
  [`eval.selection_metric`], [Score used to pick the best checkpoint: `foreground_dice`, `miou` or `mdice`.], [`foreground_dice`],
  [`eval.max_val_batches`], [Cap on validation batches; used by smoke tests.], [`null`],
)

= Appendix C --- Command Cheat-sheet

```bash
# build this PDF
./build.sh

# study inputs (local, once)
make manifest      # artifacts/manifest.csv + class_map.json
make splits        # 87 split files (standard / LOCO-14 / leave-disease-out / oracle)
make preregister   # hash everything -> artifacts/preregistration.json
make verify        # confirm the frozen inputs are unchanged

# experiments
make configs       # configs/generated/*.yaml + artifacts/experiments/plan.json
make plan          # print the compute budget (writes nothing)
uv run python scripts/05_train.py configs/smoke.yaml            # 20-iteration smoke run
uv run python scripts/05_train.py \
    configs/generated/E4_dlv3r50_loco-Apple_A2_T1_s0.yaml --resume
make report        # status board over runs/*/status.json

# cloud (run on the GPU pod -- see docs/cloud.md)
make pack-data               # tar the dataset for upload
make cloud-bootstrap         # venv + CUDA check + dataset check + hash verify + tests
make cloud-run TIER=core     # skip finished runs, resume interrupted ones

# run the test suite
make test
```

= Appendix D --- References

- Wei, T. et al. (2026) *A Large-Scale In-the-wild Dataset for Plant Disease Segmentation.* Scientific Data 13:205.
- Chen, L.-C. et al. (2018) *Encoder-Decoder with Atrous Separable Convolution (DeepLabV3+).*
- Ronneberger, O. et al. (2015) *U-Net.*
- Xie, E. et al. (2021) *SegFormer.*
- Kirillov, A. et al. (2023) *Segment Anything (SAM).*
- Li, J. et al. (2025) *EMSAM: enhanced multi-scale SAM for leaf disease segmentation.*
- Cap, Q.H. et al. (2022) *LeafGAN.*
- Divyanth, L.G. et al. (2023) *Two-stage segmentation for crop disease quantification.*
- Zhao, C. et al. (2025) *Plant Disease Segmentation Networks for Fast Severity Estimation.*
- Yang, S. et al. (2024) *From laboratory to field: cross-domain few-shot learning.*
- Dong, J. et al. (2024) *Impact of fine-tuning paradigms on unknown plant diseases.*
- Shi, T. et al. (2023) *Plant disease severity assessment using CNNs.*
- Gulrajani, D. & Lopez-Paz, D. (2021) *In Search of Lost Domain Generalization* (DomainBed). ICLR.
- Koh, P.W. et al. (2021) *WILDS: A Benchmark of in-the-Wild Distribution Shifts.* ICML.
- Sagawa, S. et al. (2020) *Distributionally Robust Neural Networks for Grouped Data* (GroupDRO). ICLR.
