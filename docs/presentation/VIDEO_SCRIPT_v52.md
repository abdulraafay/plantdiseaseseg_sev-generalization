# Final video defence — shooting script (v53)

**Thesis:** *Cross-Crop Generalisation of Deep Segmentation for Plant-Disease Localisation and Severity Estimation*
**Presenter:** Syed Abdul Raafay
**Deck:** `LJMU_MSc_Video_Defense_Syed_Abdul_Raafay.pptx` (13 slides)
**Target length:** about 10 minutes at a measured pace (130–140 words per minute)
**LJMU structure:** title, introduction (2), aim (1), literature (2), methodology (1), results and discussion (4), conclusion and future recommendations (2)

---

## 1. Before you record

- [ ] Confirm the programme title on slide 1. It currently says **“MSc Research Project”**. If your programme requires “MSc Data Science” or “MSc Machine Learning & AI”, change it before recording.
- [ ] Add your **student ID** to the title slide if your programme requires it.
- [ ] Check the supervisor’s name on slide 1: **Dr Gunjan Chhabra**. Correct.
- [ ] Record at **1080p, 16:9, 30 fps**. Use PowerPoint’s recorder, Zoom, Google Meet or ShareX.
- [ ] Use **presenter view** with these notes. Do not read the slides; the slides carry the numbers, the script carries the argument.
- [ ] Test the microphone for 10 seconds. Put it close, check for clipping, and listen back once.
- [ ] Use a quiet room, soft front light, and a plain background. Camera at eye level.
- [ ] Keep one second of silence at the start and end.
- [ ] Export **MP4 (H.264)** and upload it. Keep the PDF as a backup if fonts move on another machine.
- [ ] Do not add background music. Do not use a text-to-speech voice.

---

## 2. Delivery rules

1. **Pace:** about 135 words per minute. Slower than conversation, faster than reading.
2. **Pauses:** one beat after each headline number, and one beat between slides.
3. **Emphasis:** the four numbers that matter are **0.755 → 0.656**, **0.484 → 0.163**, **4 of 14**, and **0.917 / 0.729 → 0.859**.
4. **Hands:** point to the chart or table when you say “this chart” or “this table”. Otherwise keep your hands still.
5. **Eyes:** look at the camera at the start and end. During the middle, it is fine to look at the slide.
6. **Language:** short sentences. Say “does not” rather than “doesn’t” in the formal sections.
7. **No overclaiming:** say “associated with”, not “caused by”; say “proxy”, not “true severity”.

---

## 3. LJMU component map

| LJMU component | Slides | Time |
|---|---|---:|
| Title slide | 1 | 0:00–0:40 |
| Introduction (2 slides) | 2–3 | 0:40–2:20 |
| Aim and objective (1 slide) | 4 | 2:20–3:10 |
| Literature review (2 slides) | 5–6 | 3:10–4:55 |
| Methodology (1 slide) | 7 | 4:55–5:55 |
| Results and discussion (3–4 slides) | 8–11 | 5:55–9:30 |
| Conclusion and future recommendations (2 slides) | 12–13 | 9:30–11:00 |

---

## 4. Full script

### Slide 1 — Title (0:00–0:40)

**On screen:** thesis title, your name, student ID, programme, supervisor, school, date.

**Say:**

> Hello. My name is Syed Abdul Raafay, student ID 1229743. My thesis asks a practical question: when a segmentation model is deployed on a crop it has never seen, does the severity number it produces still mean anything?
>
> The short answer is that the mask travels much better than the number. I will show how I tested that, why it happens, and what it means for deployment.

**Delivery:** pause after “mean anything?”. Then move to slide 2.

---

### Slide 2 — The problem (0:40–1:30)

**On screen:** “A label tells you what. A grower needs how much.”

**Say:**

> Plant pests and diseases remove an estimated 8 to 41 percent of potential yield across major crops. A grower already knows the difference between a sick leaf and a healthy one. The hard decision is how much.
>
> Classification gives a label. Segmentation gives a mask, and the mask gives a fraction: the share of the image that is diseased. That fraction is the severity proxy. It is the number that changes the decision: spray or not, dose, harvest, destroy.
>
> The whole thesis rests on the difference between finding the disease and measuring it.

**Delivery:** point to the Label → Mask → Number chips, then to the three panels. Pause after “how much”.

---

### Slide 3 — The gap (1:30–2:20)

**On screen:** three shifts: seen crop, new crop, new disease.

**Say:**

> Most plant-disease models are trained and tested on the same crops, often with a random split. That answers whether the model can interpolate. It does not answer whether it transfers.
>
> Public datasets are also scraped, so near-duplicates can inflate a random split. The literature rarely separates two shifts: a new crop and a new disease. And it rarely asks whether severity, as distinct from localisation, survives either.
>
> That is the gap.

**Delivery:** point to each of the three cards in turn. Slow down on “two shifts”.

---

### Slide 4 — Aim and objectives (2:20–3:10)

**On screen:** one aim, four research questions.

**Say:**

> The aim is to test whether a model that localises disease well on seen crops can be trusted to report severity on an unseen crop.
>
> Four questions follow. RQ1: does localisation transfer? RQ2: does severity transfer? RQ3: do augmentation and pretraining change the answer? RQ4: can uncertainty flag the failures?
>
> The order matters. If the mask fails, the number is hard to interpret. If the number fails while the mask holds, that is a different problem.

**Delivery:** point to each RQ card. Pause before “The order matters”.

---

### Slide 5 — Literature review, part 1 (3:10–4:05)

**On screen:** classification → field, segmentation, severity; four architectures.

**Say:**

> Segmentation is a mature field. U-Net, DeepLabV3+, SegFormer and ConvNeXt all produce strong masks on the crops they are trained on.
>
> Severity is less mature. There are two definitions, leaf-relative and image-relative, and they agree only when the leaf fills the frame. Human assessors disagree with each other, and ordinal scales distort the distance between categories.
>
> So a severity number needs an agreement analysis, not just a correlation. That is why I report Dice, R-squared and Lin’s concordance correlation together.

**Delivery:** point to the three blocks, then to the four architecture cards. Say “R-squared” in full, not “R two”.

---

### Slide 6 — Literature review, part 2 (4:05–4:55)

**On screen:** domain shift; uncertainty and referral; the gap banner.

**Say:**

> Domain shift is well studied, but most adaptation methods need unlabelled target data. Here the new crop is completely unseen. DomainBed shows that a well-tuned ERM baseline is hard to beat, so I do not assume a specialised method will help.
>
> Uncertainty is the other literature: Monte-Carlo dropout, ensembles, entropy and maximum softmax probability. Calibration degrades under shift, and selective prediction gives a risk–coverage framework.
>
> The gap is a controlled comparison of localisation and severity under the same shift, with a mechanism and a referral test.

**Delivery:** point to the two columns, then to the green gap banner. This is a dense slide; keep the pace steady.

---

### Slide 7 — Methodology (4:55–5:55)

**On screen:** corpus pipeline, fixed recipe, metrics.

**Say:**

> I use PlantSeg: 7,774 field images with expert masks across 115 categories. I remove 328 near-duplicates with a two-stage hash and pixel check, then filter diseases with fewer than 50 images. That leaves 5,868 images, 23 crops and 58 classes, of which 14 crops support leave-one-crop-out evaluation.
>
> Four architectures are trained under one fixed recipe, so the architecture is the only variable. The primary protocol is leave-one-crop-out on 14 crops. The secondary protocol is leave-one-disease-out on 58 disease folds, of which 49 are clean disease-shift folds.
>
> E5 is the primary arm: DeepLabV3+ on 14 crops. E6 is the ConvNeXt-B robustness check on nine crops. E8 is the full disease sweep. I report foreground Dice and IoU, MAE, R-squared and CCC, against a crop-mean baseline.

**Delivery:** point along the pipeline, then to the three cards. Say “E5”, “E6”, “E8” clearly; the supervisor asked for these arms to be kept distinct.

---

### Slide 8 — Results 1: in-domain (5:55–6:40)

**On screen:** Table 5.1 and the three summary chips.

**Say:**

> On crops the model has seen, both jobs work. Dice is 0.74 to 0.81, and R-squared is 0.65 to 0.78.
>
> Localisation follows capacity: U-Net is weakest, ConvNeXt-B strongest. Severity does not follow capacity cleanly. U-Net’s R-squared is slightly above DeepLabV3+’s, so only the two larger models separate clearly.
>
> A trivial predictor that labels every pixel diseased reaches only Dice 0.36, so the overlap is real. This is the reference point. Any later failure is a failure of generalisation, not an inability to fit the task.

**Delivery:** point to the table, then the “0.36” chip. Pause after “both jobs work”.

---

### Slide 9 — Results 2: the headline (6:40–7:35)

**On screen:** paired cards and the like-for-like shift ladder.

**Say:**

> Now hold out a whole crop. On the 14 crops scored both ways, localisation drops from 0.755 to 0.656, a modest loss. Severity drops from R-squared 0.484 to 0.163. Those are paired drops of 0.098 and 0.321.
>
> On four of the fourteen crops, the model is worse than simply predicting that crop’s average severity. The chart shows the same pattern: Dice holds across crop shift and disease shift, but severity collapses to around zero.
>
> That is the headline. A mask-only report would look successful, while the number beside it would be misleading. The two outputs must be evaluated separately.

**Delivery:** pause after “0.755 to 0.656” and after “0.484 to 0.163”. Point to the chart at “the same pattern”. This is the most important slide; do not rush it.

---

### Slide 10 — Results 3: the mechanism (7:35–8:25)

**On screen:** Zucchini panels, the severity-band table, the identity banner.

**Say:**

> The failure is not a constant offset. If it were, a calibration step would fix it. The severity scores are compressed toward the mean: low severities are over-predicted, high severities under-predicted.
>
> This Zucchini case has Dice 0.917. The mask is close, but severity is 0.729 against a true 0.859. The high-severity band carries the largest error: bias minus 0.090 and MAE 0.158.
>
> The bias is exactly false-positive minus false-negative pixels divided by image area. Across 72 folds, the observed correlation of plus 0.962 and the 72-of-72 sign agreement confirm that arithmetic. They are not independent evidence of a causal effect.

**Delivery:** point to the panels, then the table, then the identity banner. Say “minus 0.090”, not “negative zero point zero nine zero”. Slow down on the identity.

---

### Slide 11 — Results 4: what helps (8:25–9:30)

**On screen:** capacity, augmentation, pretraining, uncertainty.

**Say:**

> What helps? Capacity helps. ConvNeXt-B lifts the cross-crop R-squared from 0.163 to 0.347 and removes the negative folds, but it does not close the gap.
>
> Augmentation did not help in this setup. A0 beats A1 beats A2: 0.346, 0.273, 0.210. The ablation is a single-seed screen, so I report it as a screen, not a definitive test.
>
> Pretraining matters under a matched budget. The from-scratch model has a negative R-squared in-domain and minus 1.61 cross-crop. Uncertainty gives a moderate triage signal: AUROC 0.66 to 0.70, 1.7 times enrichment at a 5 percent review budget, and a 23 percent cut in retained-image MAE at 50 percent, against 0 percent for random and 75 to 78 percent for an oracle. It is a triage tool, not a solution.

**Delivery:** point to each card. Pause after “it does not close the gap”.

---

### Slide 12 — Conclusion (9:30–10:15)

**On screen:** answers, contribution, objectives.

**Say:**

> So the answers are: RQ1, localisation transfers on average, but it is weakest on small lesions. RQ2, severity does not; it is compressed toward the mean. RQ3, capacity helps, augmentation did not help in this setup, pretraining matters. RQ4, uncertainty gives a moderate referral signal.
>
> The contribution is the cleaned corpus, the controlled four-arm comparison, the separation of localisation from severity, the mechanism, and the referral analysis.
>
> Five objectives are met. The sixth is partly met: the signal is real, but moderate and uneven across crops.

**Delivery:** count the four answers on your fingers, one per RQ. Pause before “Five objectives”.

---

### Slide 13 — Reflection and recommendations (10:15–11:00)

**On screen:** limitations, future work, for practice.

**Say:**

> The limitations are real. Severity is an image-relative proxy, not leaf area. The main sweeps use one seed. Nine disease folds are crop-and-disease holdouts. And the E5 test sets include 339 below-support images, which I document.
>
> What I would do next: a causal mask intervention, leaf-relative severity, and external crop validation. For practice: validate on the deployment crop, report severity in bands rather than a precise number, and use uncertainty to triage.
>
> The biggest lesson for me was that evaluation design matters more than model choice. I would freeze the evaluation protocol earlier and run the disease-shift sweep before the augmentation screen, because that would have made the like-for-like comparison the organising principle from the start.
>
> Severity is the quantity that changes a decision. It deserves its own validation. Thank you.

**Delivery:** slow down on the reflection. Look at the camera for the final two sentences. Hold for one second after “Thank you”.

---

## 5. One-page cue card

| Slide | Say this | Key number |
|---:|---|---|
| 1 | Mask travels; number may not | — |
| 2 | Label → mask → number | 8–41% |
| 3 | Two shifts: crop, disease | — |
| 4 | One aim, four questions | — |
| 5 | Segmentation mature; severity weak | Dice / R² / CCC |
| 6 | Shift studied; comparison missing | — |
| 7 | One corpus, one recipe, two holdouts | 5,868 · 23 · 58 · 14 |
| 8 | In-domain works | Dice 0.74–0.81 · R² 0.65–0.78 |
| 9 | Localisation survives; severity does not | 0.755 → 0.656 · 0.484 → 0.163 · 4/14 |
| 10 | Compressed, not offset | 0.917 · 0.729 → 0.859 · ρ +0.962 |
| 11 | Capacity helps; augmentation did not help here | 0.163 → 0.347 · A0>A1>A2 |
| 12 | Answers and contribution | 0.755→0.656 · 0.484→0.163 |
| 13 | Limits, next steps, lesson | 339 · one seed · 9 folds |

---

## 6. Likely questions (optional preparation)

**Q1. Why is the paired comparison the headline, not the pooled in-domain number?**
Because the pooled number averages four models over the full test set, while the paired number uses the same 14 crops that are scored under crop shift. Only the paired comparison is like-for-like. The thesis reports both, and the abstract uses the paired drop.

**Q2. Is the severity failure just a calibration problem?**
No. A constant offset could be calibrated away. The predictions are compressed toward the mean, and the CCC decomposition puts the loss in precision, not scale or location. The regression slope is 0.59–0.68, so a single rescaling would not fix it.

**Q3. Why does augmentation hurt?**
A0 beats A1 beats A2 under crop shift. The likely reason is that geometric and photometric variation push the model away from the target crop’s appearance, but this is a single-seed screen. I report it as a screen, not a definitive effect.

**Q4. Why image-relative severity rather than leaf-relative?**
PlantSeg provides disease masks but not leaf-region masks, so leaf-relative severity is not directly available. Image-relative severity is a reproducible proxy, and I state that limitation. Leaf-relative severity is the next step.

**Q5. Is the mechanism circular?**
The correlation is an arithmetic consequence of the identity, and I say so. The value is that it explains the direction of the error and tells you which term dominates in which severity band. It is a decomposition, not a causal claim.

**Q6. Why only 14 crops for leave-one-crop-out?**
Only 14 crops have enough images to support a held-out fold after duplicate removal and the minimum-support filter. The remaining crops are still in the in-domain and disease-shift analyses.

**Q7. How robust is the uncertainty result?**
It is moderate and architecture-robust: AUROC 0.66–0.70 across ConvNeXt-B and DeepLabV3+, with 1.7× enrichment at a 5% review budget. It is useful for triage, not for certifying a prediction.

**Q8. What would you do differently?**
Freeze the evaluation protocol earlier, run the disease-shift sweep before the augmentation screen, and pre-register the like-for-like comparison. That would have made the headline comparison the organising principle from the start.

---

## 7. Final check before upload

- [ ] The video is 1080p and the audio is clear.
- [ ] The video opens with the title slide and ends on slide 13.
- [ ] No slide is skipped and no slide is out of order.
- [ ] The four headline numbers are audible and not rushed.
- [ ] The file is MP4/H.264 and plays on a second device.
- [ ] The PDF of the deck is kept as a backup.
- [ ] The video link is added to the links document.
