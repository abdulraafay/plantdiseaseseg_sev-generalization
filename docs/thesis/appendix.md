# Appendix A: Research Proposal

*Reproduced from the approved research proposal submitted in August 2026. The contents, lists and abbreviations below reproduce the proposal's front matter; page numbers refer to this thesis. Table and figure numbers use the appendix style (A.x). Bibliographic details in the reference list have been updated to the versions of record.*

**Cross-Crop Generalisation of Deep Segmentation Models for Plant-Disease Localisation and Severity Proxying in the Wild**

Syed Abdul Raafay

Research Proposal

August 2026


## Contents

| Section | Page |
|---|---|
| Abstract | 80 |
| 1. Background | 81 |
| 2. Literature Review | 82 |
| 2.1 Plant-disease segmentation in field conditions | 82 |
| 2.2 Segmentation-based severity estimation | 83 |
| 2.3 Cross-domain generalisation, augmentation and transfer learning | 83 |
| 2.4 Uncertainty estimation and out-of-distribution referral | 84 |
| 2.5 Research gap | 84 |
| 3. Research Questions | 84 |
| 4. Aim and Objectives | 85 |
| 5. Significance of the Study | 85 |
| 6. Scope of the Study | 85 |
| 7. Research Methodology | 86 |
| 7.1 Dataset | 86 |
| 7.2 Proxy severity from segmentation masks | 87 |
| 7.3 Models and baselines | 88 |
| 7.4 Generalisation, augmentation and transfer learning (RQ3) | 88 |
| 7.5 Severity validation (RQ2) | 89 |
| 7.6 Uncertainty-based referral (RQ4) | 89 |
| 7.7 Evaluation metrics | 89 |
| 7.8 Tools and workflow | 90 |
| 8. Requirements and Resources | 90 |
| 9. Research Plan | 90 |
| References | 92 |

## List of Tables

| Table | Page |
|---|---|
| Table A.1 — Research plan, risks and contingencies | 91 |
| Table A.2 — Research Project Activity Gantt Chart | 92 |

## List of Figures

| Figure | Page |
|---|---|
| Figure A.1 — Proposed segmentation and mask-ratio severity-estimation pipeline | 88 |

## List of Abbreviations

| Abbreviation | Meaning |
|---|---|
| CNN | Convolutional Neural Network |
| DL | Deep Learning |
| Dice | Dice Similarity Coefficient |
| GAN | Generative Adversarial Network |
| IoU | Intersection over Union |
| mIoU | mean Intersection over Union |
| MAE | Mean Absolute Error |
| OOD | Out-of-Distribution |
| R² | Coefficient of Determination |
| SAM | Segment Anything Model |

*The contents, lists and abbreviations above reproduce the front matter of the submitted proposal. Page numbers refer to this thesis, and table and figure numbers use the appendix style (A.x).*

## Abstract

Plant diseases cause an estimated 20–40% of global crop yield loss each year, and timely, quantitative assessment of disease severity is essential for effective, proportionate treatment. Existing computer-vision systems that go beyond disease classification to estimate severity are largely confined to single crops imaged under controlled laboratory conditions; and although in-the-wild disease-segmentation datasets have recently appeared, quantitative severity estimation on such imagery—and its consistency across crops and diseases—remains largely unexamined. This study addresses that gap by developing a segmentation-based system that estimates disease severity from in-the-wild crop images and examines whether those estimates remain reliable across different crops, diseases, and lighting conditions. Using the recently released PlantSeg dataset (7,774 in-the-wild images with expert-verified disease masks across 115 plant–disease categories), the work segments diseased regions and computes a proxy severity from the predicted mask as the proportion of image area that is diseased (the mask ratio)—a quantity directly derivable from the PlantSeg annotations, since the dataset provides disease masks but no leaf-region or severity labels. Semantic-segmentation architectures (U-Net, DeepLabV3+, SegFormer, and a Segment Anything Model variant) are trained and compared, and cross-crop and cross-disease evaluation splits test generalisation. Data-augmentation and transfer-learning strategies are assessed for their effect on cross-group performance, and an uncertainty-based mechanism flags low-quality or out-of-distribution images for manual review. Segmentation quality is measured with Dice and Intersection-over-Union, and proxy-severity accuracy with mean absolute error and the coefficient of determination between the predicted and ground-truth mask ratios. The expected outcome is a validated, reproducible framework and an evidence-based account of where segmentation-based severity estimation succeeds and fails under real-world conditions.

## 1. Background

Plant diseases pose a serious and persistent threat to global agricultural productivity. Globally, an estimated 20–40% of crop yield is lost to plant diseases each year, with annual economic losses exceeding US$220 billion (Wei et al. 2026). Early and accurate diagnosis is therefore critical to minimising these losses and safeguarding food security. Traditional diagnosis relies on manual inspection by plant pathologists, who are not always available in a timely manner and typically specialise in only a limited range of diseases, making large-scale, consistent assessment difficult.

Advances in deep learning and computer vision have made automated plant-disease analysis a central component of precision agriculture. Much of this work addresses disease classification (assigning a disease label to an image) or detection (drawing a bounding box around an affected region), which establish that a disease is present but not the extent to which a plant is affected. For practical decision-making—such as setting fungicide application rates or deciding whether to quarantine part of a field—the more actionable quantity is disease severity: the proportion of plant tissue showing visible symptoms. Semantic segmentation, which classifies every pixel, provides the fine-grained localisation from which such a proportion can be estimated.

Two limitations constrain current severity-estimation research. First, most severity work is trained and evaluated on controlled laboratory datasets (for example PlantVillage), in which each image contains a single leaf against a uniform background; models developed on such data generalise poorly to real, in-field imagery with complex backgrounds, occlusion, and variable lighting (Wei et al. 2026). Second, severity methods are typically developed for a single crop or disease, and it remains unclear whether a severity estimator calibrated on one crop behaves consistently on others. The recent PlantSeg dataset (Wei et al. 2026) is the first large-scale, in-the-wild plant-disease segmentation benchmark with expert-verified pixel masks, yet the strongest reported baseline reaches only 46.24% mean Intersection-over-Union, underscoring both the difficulty of the task and the substantial room for methodological contribution.

This research is positioned precisely at that gap. It develops a segmentation-based severity-estimation system for in-the-wild conditions and, critically, evaluates whether severity estimates remain reliable across crops, diseases, and lighting conditions—an aspect that existing single-crop, laboratory-oriented studies do not address. Beyond its academic contribution, the work has direct real-world relevance to precision agriculture and to smallholder-farming contexts, where accessible, automated severity assessment could support earlier and more proportionate intervention.

## 2. Literature Review

### 2.1 Plant-disease segmentation in field conditions

Semantic-segmentation architectures developed for natural images—including the DeepLab family (Chen et al. 2018) and transformer-based models such as SegFormer (Xie et al. 2021)—achieve strong results on generic benchmarks but struggle with plant disease, where symptoms are often small, diffuse, and low-contrast. Wei et al. (2026) introduced PlantSeg to address the scarcity of in-the-wild segmentation data and benchmarked a broad range of CNN, transformer, and hybrid models; the best-performing model (ConvNeXt-L) reached only 46.24% mIoU. Their analysis identifies three recurring failure modes that any field-oriented system must confront: small and sparse lesions (which are frequently missed), highly irregular or fragmented lesion shapes, and lesions near leaf edges that are confused with background.

A prominent recent direction adapts the Segment Anything Model (SAM; Kirillov et al. 2023) to leaf disease. EMSAM (Li et al. 2025) applies parameter-efficient adapter tuning to SAM, combining a Local Feature Extraction Module (for lesion boundaries and fine detail) with a Global Feature Extraction Module (a Multi-Scale Adaptive Adapter over the vision-transformer blocks), fused through cross-branch and channel attention to handle blurred boundaries and complex shapes, and trained with a joint segmentation–classification loss. On the PlantVillage dataset it improves on the second-best comparator by 2.45% in Dice and 6.91% in IoU, reaching Dice scores of about 0.84 and 0.82 on moderate- and severe-disease images respectively. Notably, however, EMSAM was evaluated on PlantVillage—controlled, single-leaf, uniform-background imagery—so its effectiveness on cluttered in-the-wild data such as PlantSeg is unproven; it therefore serves in this study as a strong contemporary baseline whose transfer to field conditions is itself worth testing.

### 2.2 Segmentation-based severity estimation

A well-established approach quantifies severity as the ratio of diseased area to leaf area obtained from segmentation masks. Divyanth et al. (2023) proposed a two-stage pipeline that first segments the leaf and then segments lesions, computing severity as (A_d / A_l) × 100, and reported strong agreement with ground truth (R² = 0.96) on a single crop. Zhao et al. (2025) extended segmentation-based severity estimation to natural field scenarios, defining severity from the proportion of diseased pixels and releasing field-oriented datasets. A broader review of CNN-based severity assessment (Shi et al. 2023) surveys these methods and their evaluation metrics—principally Dice/IoU for segmentation quality and error-based measures such as MAE and R² for severity accuracy. Critically, the disease-to-leaf-area formulation depends on a clean, segmentable leaf to define the denominator (A_l); this is available in controlled single-leaf images but not in cluttered in-the-wild scenes that contain stems, multiple leaves, hands, and highly variable zoom. This limitation directly motivates the image-relative proxy-severity formulation adopted in this study (Section 7.2).

### 2.3 Cross-domain generalisation, augmentation and transfer learning

A recurring finding is that models trained in one visual domain degrade sharply when applied to another. Yang et al. (2024) demonstrate this directly for plant disease: few-shot recognition models trained within a single domain such as PlantVillage lose accuracy sharply when generalised to field datasets. They propose a cross-domain few-shot learning framework—integrating a Brownian distance covariance module into metric-based, optimisation-based, and non-meta-learning variants—and evaluate it across six public source datasets with inconsistent feature distributions, reporting, for example, around 79.5% accuracy on a cross-scene potato recognition task under a 5-way one-shot setting. Although Yang et al. (2024) address classification rather than segmentation, the lesson transfers: performance measured on same-domain random splits overstates real-world generalisation, which motivates the explicit cross-crop and cross-disease evaluation adopted here. Data augmentation is a common mitigation: Cap et al. (2022) proposed LeafGAN, an attention-guided generative augmentation method that improves diagnostic performance and generalisation to new environments more effectively than generic augmentation. Transfer learning from large-scale pretraining is similarly standard practice for improving robustness under limited labelled data. These strands directly inform this study's third research question.

### 2.4 Uncertainty estimation and out-of-distribution referral

For a system to be trustworthy in deployment, it must recognise inputs it cannot reliably assess. Research on unknown-disease recognition (Dong et al. 2024) examines how fine-tuning paradigms affect a model's ability to handle diseases or conditions absent from training, and connects to the broader literature on uncertainty quantification and out-of-distribution detection. This underpins the present study's referral mechanism, which flags low-quality or out-of-distribution images for manual review rather than returning an unreliable severity estimate.

### 2.5 Research gap

In summary, segmentation-based severity estimation is well established for single crops under controlled conditions; in-the-wild segmentation data now exists (PlantSeg) but remains challenging; and cross-domain degradation, augmentation, and uncertainty are each studied in isolation. What has not been established is whether segmentation-derived severity estimation remains reliable and consistent across multiple crops and diseases in real field imagery, nor how augmentation, transfer learning, and uncertainty-based referral jointly affect that reliability. This study addresses that specific, unfilled gap.

## 3. Research Questions

**RQ1.** How accurately can diseased regions be segmented in natural, in-the-wild field images across a range of crops and diseases?

**RQ2.** How reliable and consistent is the segmentation-derived (mask-ratio) severity estimate across different crops, diseases, and lighting conditions?

**RQ3.** Which data-augmentation and transfer-learning strategies most improve cross-crop and cross-disease generalisation?

**RQ4.** Can uncertain, low-quality, or out-of-distribution images be automatically identified and flagged for manual review?

## 4. Aim and Objectives

**Aim:** To develop and rigorously evaluate a segmentation-based system that estimates disease severity from in-the-wild crop images and that generalises reliably across different crops and diseases.

**Objectives:**

1. To train and evaluate a disease-region segmentation model on in-the-wild imagery.
2. To compute a proxy disease-severity measure as the diseased proportion of the image (mask ratio), and to validate the predicted severity against the ground-truth mask ratio.
3. To compare representative segmentation architectures (U-Net, DeepLabV3+, SegFormer, and a SAM-based model) against the PlantSeg baseline.
4. To evaluate cross-crop and cross-disease generalisation and quantify the effect of augmentation and transfer-learning strategies.
5. To design and evaluate an uncertainty-based referral mechanism for identifying unreliable inputs, and to analyse the system's principal failure modes.

## 5. Significance of the Study

This study contributes both a methodological advance and a practical tool. Methodologically, it moves beyond disease detection toward the more decision-relevant problem of severity estimation, and it provides—apparently for the first time—an evidence-based account of how reliably segmentation-derived severity transfers across crops and diseases under real field conditions. In doing so it also produces a reproducible evaluation protocol and a characterisation of failure modes on the challenging PlantSeg benchmark, both of value to the research community working on in-the-wild plant-disease analysis.

Practically, automated severity estimation supports proportionate intervention: agronomists and growers can prioritise treatment, calibrate fungicide application rates, and target monitoring based on quantified severity rather than binary presence/absence. The beneficiaries therefore include growers and smallholder farmers (through more accessible assessment), agronomists and crop-protection advisers, developers of precision-agriculture and mobile-diagnosis systems, and the academic community advancing robust, trustworthy agricultural AI.

## 6. Scope of the Study

**What the study will cover:**

- In-the-wild imagery from the PlantSeg dataset, focusing on a defined and manageable subset of crops and diseases to make severity estimation tractable and interpretable.
- Proxy disease severity computed as the diseased proportion of the image (mask ratio) from segmentation masks, rather than a disease-to-leaf-area ratio.
- A comparison of representative segmentation architectures and of augmentation and transfer-learning strategies for cross-group generalisation.
- An uncertainty-based referral mechanism and a structured analysis of failure modes.

**What is intentionally left out:**

- A true disease-to-leaf-area severity ratio, since PlantSeg does not annotate leaf regions; severity is reported as an image-relative proxy, with the associated limitations acknowledged (Section 7.2).
- Real-time or on-device (edge) deployment; the study is an offline research investigation.
- True three-dimensional or physiological tissue severity, disease classification as an end goal, treatment recommendation, and detection of pre-symptomatic or non-visible disease.

## 7. Research Methodology

The research adopts a quantitative, experimental methodology, in which segmentation and severity-estimation models are trained on a public dataset and evaluated against defined quantitative metrics.

### 7.1 Dataset

The primary dataset is PlantSeg (Wei et al. 2026), comprising 7,774 in-the-wild images with expert-verified pixel-level disease masks spanning 115 plant–disease categories across 34 host plants, released under a CC BY-NC 4.0 licence with a fixed 70/10/20 train/validation/test split. A characteristic established directly from the dataset documentation, and central to this study's design, is that PlantSeg provides pixel-level disease masks together with a per-image mask ratio (the proportion of image pixels that are diseased), but does not annotate leaf regions and does not provide a disease-severity label (i.e. there is no disease-to-leaf-area ratio in the dataset). Where cross-dataset evaluation is required, PlantDoc and PlantVillage may be used as auxiliary sources.

### 7.2 Proxy severity from segmentation masks

The ideal severity measure is the disease-to-leaf-area ratio used by Divyanth et al. (2023) in controlled single-leaf images, (A_d / A_l) × 100. On PlantSeg this is not feasible: the dataset provides no leaf annotation, and its in-the-wild images routinely contain stems, roots, multiple overlapping leaves, hands, and highly variable zoom, so a single visible leaf—and hence a reliable denominator A_l—cannot be defined. Severity is therefore operationalised as a proxy: the mask ratio, i.e. the number of predicted diseased pixels divided by the total number of image pixels, expressed as a percentage. This replaces the ill-defined leaf-area denominator with the whole image as a fixed reference, and—importantly—it is a quantity that PlantSeg also provides for the ground-truth masks, which makes direct validation possible (Section 7.5).

S = (A_d / A_img) × 100    (Eq. 1)

where A_d is the number of predicted diseased pixels and A_img the total number of image pixels. Because the proxy depends only on distinguishing diseased pixels from everything else, the segmentation task underlying it is binary disease-versus-background segmentation, which decouples severity estimation from the far harder 115-way disease classification benchmark and makes the target tractable within the project's scope.

![Figure A.1 — Proposed segmentation and mask-ratio severity-estimation pipeline.](../figures/rp_pipeline.png)

### 7.3 Models and baselines

For the disease-segmentation stage, representative architectures spanning CNN, transformer, and foundation-model designs are trained and compared: U-Net (Ronneberger et al. 2015), DeepLabV3+ (Chen et al. 2018), SegFormer (Xie et al. 2021), and a SAM-based model in the spirit of EMSAM (Li et al. 2025). Performance is benchmarked against the PlantSeg reference results to contextualise the contribution, noting that the mask-ratio proxy requires only disease-versus-background segmentation rather than the full multi-class task.

### 7.4 Generalisation, augmentation and transfer learning (RQ3)

To evaluate generalisation rather than memorisation, models are assessed under cross-crop and cross-disease splits—training on one set of crops/diseases and testing on held-out ones—in addition to the standard split. The effect of augmentation strategies (geometric transforms and generative augmentation following LeafGAN, Cap et al. 2022) and of transfer-learning strategies (ImageNet pretraining and in-domain pretraining) on cross-group performance is quantified.

### 7.5 Severity validation (RQ2)

Because the proxy severity (the mask ratio) is computable from the ground-truth disease masks that PlantSeg provides, predicted severity can be validated directly: MAE and R² are reported between the mask ratio derived from the predicted mask and that derived from the ground-truth mask, across crops, diseases, and lighting conditions. This is a proxy-versus-proxy comparison—it measures how faithfully the model reproduces the true diseased-area coverage, not agreement with an independent agronomic severity score, which the dataset does not contain. That absence is acknowledged as a limitation; a small expert-reviewed sample may be used to sanity-check whether the proxy tracks perceived severity.

### 7.6 Uncertainty-based referral (RQ4)

An uncertainty-based mechanism—using predictive confidence/entropy and out-of-distribution scoring—flags low-quality or out-of-distribution images for manual review. Its usefulness is measured by the precision and recall with which genuinely unreliable cases are flagged.

### 7.7 Evaluation metrics

- Segmentation quality: Dice coefficient and Intersection-over-Union (mIoU), consistent with the PlantSeg benchmark.

Dice = 2 |P ∩ G| / ( |P| + |G| )    (Eq. 2)

IoU = |P ∩ G| / ( |P| + |G| − |P ∩ G| )    (Eq. 3)

- Proxy-severity accuracy: mean absolute error (MAE) and coefficient of determination (R²) between predicted and ground-truth mask ratios.

MAE = (1/N) Σ | Ŝ_i − S_i |    (Eq. 4)

R² = 1 − [ Σ (S_i − Ŝ_i)² ] / [ Σ (S_i − S̄)² ]    (Eq. 5)

where P and G are the predicted and ground-truth diseased-pixel sets; S_i and Ŝ_i the ground-truth and predicted mask-ratio severity for image i; S̄ the mean ground-truth severity; and N the number of images.

- Referral quality: precision and recall of flagged unreliable cases.
- Failure analysis: qualitative and quantitative breakdown by lesion size, shape irregularity, leaf-edge proximity, occlusion, lighting, framing/zoom, and visually similar disease pairs, following the failure taxonomy reported for PlantSeg.

### 7.8 Tools and workflow

Experiments are implemented in Python with PyTorch and the MMSegmentation toolbox, using the Segment Anything Model, OpenCV, and Albumentations for pre-processing and augmentation, and scikit-learn and Matplotlib for evaluation and visualisation. Training uses cloud GPUs (Google Colab Pro or Kaggle), which are sufficient for fine-tuning the selected models on a defined subset of the dataset.

## 8. Requirements and Resources

- Software: Python; PyTorch; MMSegmentation; Segment Anything Model; OpenCV; Albumentations; scikit-learn; Matplotlib; Jupyter/Colab notebooks.
- Hardware: GPU compute via Google Colab Pro or Kaggle Notebooks.
- Data: PlantSeg (primary; CC BY-NC 4.0, via Zenodo); PlantDoc and PlantVillage (optional, for cross-dataset checks); LeafGAN-style generative augmentation (optional).

## 9. Research Plan

The project runs from 20 August to 2 December—approximately fifteen weeks—and is organised into six phases with the dates given below. As the schedule is tight, writing proceeds incrementally alongside the experimental work. Each phase carries an identified risk and a contingency.

Table A.1 — Research plan, risks and contingencies.

| Period | Activity | Risk → contingency |
|---|---|---|
| 20 Aug – 6 Sep | Literature review; environment setup; PlantSeg acquisition and subset definition; define the disease-versus-background segmentation task and the mask-ratio proxy-severity computation. | Extreme background clutter and zoom variability inflate proxy-severity variance → analyse severity within crop/disease groups and as a relative/ordinal measure, and report framing sensitivity. |
| 7–21 Sep | Baseline disease segmentation (U-Net, DeepLabV3+, SegFormer); reproduce PlantSeg-style results on the chosen subset. | Compute limits / long training → reduce class subset, use smaller backbones and mixed-precision training. |
| 22 Sep – 12 Oct | Implement the mask-ratio proxy-severity computation from predicted masks; validate against the ground-truth mask ratio (MAE, R²); begin drafting the methodology. | No agronomic severity label → validate against the ground-truth mask ratio and sanity-check a small expert-reviewed sample; state as a limitation. |
| 13–31 Oct | Cross-crop / cross-disease generalisation experiments; augmentation and transfer-learning comparisons; add the SAM-based model; draft results as they are produced. | Severe class imbalance harms rare classes → apply weighted/focal loss and targeted augmentation. |
| 1–14 Nov | Uncertainty-based referral mechanism; systematic failure-mode analysis; consolidate results and figures. | Referral thresholds unstable → calibrate on the validation split and report sensitivity. |
| 15 Nov – 2 Dec | Complete the write-up; finalise figures and tables; revise with supervisor feedback; submit the dissertation. | Writing/review delays → rely on the methodology and results already drafted from late September, and seek early supervisor feedback. |

Table A.2 — Research Project Activity Gantt Chart

![](../figures/rp_gantt_redrawn.png)

*The chart is redrawn from the submitted proposal for legibility; the activities, start days and durations are unchanged.*

## References

Cap, Q.H., Uga, H., Kagiwada, S. and Iyatomi, H. (2022) 'LeafGAN: an effective data augmentation method for practical plant disease diagnosis', *IEEE Transactions on Automation Science and Engineering*, 19(2), pp. 1258–1267. doi:10.1109/TASE.2020.3041499.

Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F. and Adam, H. (2018) 'Encoder-decoder with atrous separable convolution for semantic image segmentation', in *Proceedings of the European Conference on Computer Vision (ECCV)*, pp. 833–851. doi:10.1007/978-3-030-01234-2_49.

Divyanth, L.G., Ahmad, A. and Saraswat, D. (2023) 'A two-stage deep-learning based segmentation model for crop disease quantification based on corn field imagery', *Smart Agricultural Technology*, 3, article 100108. doi:10.1016/j.atech.2022.100108.

Dong, J., Fuentes, A., Zhou, H., Jeong, Y., Yoon, S. and Park, D.S. (2024) 'The impact of fine-tuning paradigms on unknown plant diseases recognition', *Scientific Reports*, 14(1), article 17900. doi:10.1038/s41598-024-66958-2.

Kirillov, A. et al. (2023) 'Segment anything', in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 3992–4003. doi:10.1109/ICCV51070.2023.00371.

Li, J., Feng, Q., Zhang, J. and Yang, S. (2025) 'EMSAM: enhanced multi-scale segment anything model for leaf disease segmentation', *Frontiers in Plant Science*, 16, article 1564079. doi:10.3389/fpls.2025.1564079.

Ronneberger, O., Fischer, P. and Brox, T. (2015) 'U-Net: convolutional networks for biomedical image segmentation', in *Medical Image Computing and Computer-Assisted Intervention (MICCAI 2015)*, Lecture Notes in Computer Science, 9351, pp. 234–241. doi:10.1007/978-3-319-24574-4_28.

Shi, T., Liu, Y., Zheng, X., Hu, K., Huang, H., Liu, H. and Huang, H. (2023) 'Recent advances in plant disease severity assessment using convolutional neural networks', *Scientific Reports*, 13(1), article 2336. doi:10.1038/s41598-023-29230-7.

Wei, T., Chen, Z., Yu, X., Chapman, S., Melloy, P. and Huang, Z. (2026) 'A large-scale in-the-wild dataset for plant disease segmentation', *Scientific Data*, 13(1), article 205. doi:10.1038/s41597-025-06513-4.

Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J.M. and Luo, P. (2021) 'SegFormer: simple and efficient design for semantic segmentation with transformers', in *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*, pp. 12077–12090.

Yang, S., Feng, Q., Zhang, J., Yang, W., Zhou, W. and Yan, W. (2024) 'From laboratory to field: cross-domain few-shot learning for crop disease identification in the field', *Frontiers in Plant Science*, 15, article 1434222. doi:10.3389/fpls.2024.1434222.

Zhao, C., Li, C., Wang, X., Wu, X., Du, Y., Chai, H., Cai, T., Xiang, H. and Jiao, Y. (2025) 'Plant disease segmentation networks for fast automatic severity estimation under natural field scenarios', *Agriculture*, 15(6), article 583. doi:10.3390/agriculture15060583.

<!-- pagebreak -->

# Appendix B: Ethics and Data-Use Statement

This study used only the public PlantSeg v7 release (Wei et al. 2026), available from Zenodo at https://doi.org/10.5281/zenodo.17719108, containing 7,774 in-the-wild image–mask pairs. The data descriptor states that the image data were licensed for free use in research and that the dataset is released under CC BY-NC 4.0. No human participants, personally identifiable information, animals, or primary data collection were involved; the study is a secondary analysis of a public, non-personal dataset. The dataset was used within the non-commercial terms of its licence, and all images reproduced in this thesis are attributed to Wei et al. (2026). The release was accessed on 9 December 2026.

As the dataset does not contain any human participants or personal data, it is therefore outside the scope of ethical review, and no ethical approval was required.

The dataset contains 7,774 image–mask pairs across 34 host plants and 115 plant–disease categories. Of these images, 7,741 are recorded in the dataset metadata as CC BY-NC and 33 as CC0; the release as a whole is distributed under CC BY-NC 4.0.

<!-- pagebreak -->

# Appendix C: Environment and Configuration

All training and evaluation ran on a single NVIDIA L40S GPU with 48 GB of memory,
under Linux (kernel 6.8), CUDA 13.0 and driver 595.91.07. The software stack was
Python 3.11.10, PyTorch 2.14.1+cu130, torchvision 0.29.1, NumPy 2.4.6, SciPy
1.17.1, pandas 3.0.6, Albumentations 2.0.8 and timm 1.0.30. The resolved environment
is archived as `artifacts/environment.lock` in the project repository. The analysis code is available at https://github.com/abdulraafay/plantdiseaseseg_sev-generalization, and the PlantSeg v7 dataset is available at https://doi.org/10.5281/zenodo.17719108 (accessed 9 December 2026).

The 111 completed runs used 88.7 GPU-hours in total. Every run wrote a resolved
configuration, a status record and its evaluation output, so each number in
Chapter 5 can be traced to a run directory.

Table C.1 — Training configuration used for every headline run.
| setting | value |
|---|---|
| input resolution | 512 × 512 |
| batch size | 8 |
| precision | automatic mixed precision (AMP) |
| iterations | 20,000 |
| optimiser | AdamW |
| learning rate | 6 × 10⁻⁵ |
| weight decay | 0.01 |
| gradient clipping | 1.0 |
| learning-rate schedule | linear warm-up, 1,500 iterations; polynomial decay, power 0.9 |
| loss | weighted cross-entropy + Dice (`ce_dice`) |
| class-weight cap | 15× |
| Dice weight | 0.5 |
| seed | 0 |
| checkpoint selection | best foreground Dice on the training-domain validation split |

Three settings matter. Checkpoint selection used a validation split drawn only
from the training crops, so the held-out crop never influenced it. Every arm used
the same 20,000-iteration schedule. The seed was fixed at 0; seed-to-seed variance
is not estimated (Section 5.23). Code and results are archived; images and masks
come from the Zenodo release in Appendix B.


