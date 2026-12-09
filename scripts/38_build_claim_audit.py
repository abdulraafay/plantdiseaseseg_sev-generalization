#!/usr/bin/env python
"""Build the Chapter 2 claim-compliance workbook.

One Excel file, one sheet per chapter.  Chapter 2 is populated; the other
chapter sheets are placeholders for the next passes.  The audit is deliberately
conservative: a claim is marked "Supported" only when the cited passage (abstract,
first page or full text) actually states it.
"""
from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "thesis" / "claim_audit.xlsx"

HEADERS = [
    "ID", "Section", "Claim", "Sentence / excerpt", "Citation", "Source PDF",
    "Claim type", "Verification", "Evidence from source", "Location",
    "Status", "Proposed action", "Priority", "Resolution",
]

RESOLUTIONS = {
    "C2-01": "Softened: removed 'first serious attempts'.",
    "C2-02": "Changed 'best-known' to 'widely used'.",
    "C2-03": "Changed 'the standard benchmark' to 'a standard benchmark'.",
    "C2-09": "Added citations (Mohanty; Singh; Barbedo).",
    "C2-10": "Softened to 'many public datasets'; added Singh/Northcutt/Barz; cross-reference corrected to 2.6.",
    "C2-11": "Added Bock and Chiang & Bock citations.",
    "C2-14": "Changed 'most relevant review' to 'a key review'.",
    "C2-17": "Framed as a limitation of the reviewed work.",
    "C2-18": "Changed 'most relevant review' to 'a key review'.",
    "C2-20": "Changed 'remains the default' to 'became widely used'.",
    "C2-23": "Rewritten: 'revisited atrous convolution and augmented ASPP'.",
    "C2-28": "Restricted to resolution change; removed 'domain'.",
    "C2-29": "Removed unsupported 'reused widely' clause.",
    "C2-34": "Changed 'standard stabiliser' to 'common practice'.",
    "C2-47": "Added citations (Mohanty; Singh).",
    "C2-49": "Softened 'produces' to 'can produce' and named the two problems.",
    "C2-52": "Changed 'clearest' to 'a clear'.",
    "C2-53": "Reframed as a general perceptual-hash description.",
    "C2-46": "Removed the plant-specific claim; retained a supported general statement about image synthesis.",
}

ROWS = [
    # ---------------- 2.2
    ("C2-01", "2.2", "Early work framed recognition as classification",
     "The first serious attempts at automated plant-disease recognition treated the task as classification.",
     "None", "", "Priority / uncited", "Not applicable",
     "No citation supports the priority claim 'first serious attempts'.",
     "§2.2", "Needs source",
     "Soften to 'Early work on automated recognition...' or cite a review.",
     "High"),
    ("C2-02", "2.2", "PlantVillage is the best-known collection",
     "PlantVillage (Hughes and Salathé 2015) is the best-known collection: tens of thousands of single leaves photographed under controlled conditions.",
     "Hughes and Salathé 2015",
     "Hughes (2015) - An open access repository of images on.pdf",
     "Priority / description", "First page",
     "Title/abstract: 'An open access repository of images on plant health to enable the development of mobile disease diagnostics'.",
     "p.1", "Partly supported",
     "'best-known' is evaluative; use 'widely used' unless a usage source is added.",
     "Medium"),
    ("C2-03", "2.2", "PlantVillage became the standard benchmark",
     "Its size and clean labelling made it the standard benchmark.",
     "Hughes and Salathé 2015",
     "Hughes (2015) - An open access repository of images on.pdf",
     "Priority / evaluative", "First page",
     "The paper presents the repository; it does not itself claim 'standard benchmark'.",
     "p.1", "Partly supported",
     "Soften to 'a standard benchmark', or support the claim with a usage citation.",
     "Medium"),
    ("C2-04", "2.2", "Mohanty reported very high accuracy",
     "Mohanty et al. (2016) trained convolutional networks on PlantVillage and reported very high accuracy.",
     "Mohanty et al. 2016",
     "Mohanty (2016) - Using Deep Learning for Image-Based Plant Disease.pdf",
     "Quantitative", "Full text",
     "The trained model achieves an accuracy of 99.35% on a held-out test set.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-05", "2.2", "Mohanty's models dropped on field images",
     "The same models, however, performed poorly when tested on images taken in ordinary field conditions.",
     "Mohanty et al. 2016",
     "Mohanty (2016) - Using Deep Learning for Image-Based Plant Disease.pdf",
     "Quantitative", "Full text",
     "When tested on images taken under conditions different from training, the model's accuracy is reduced substantially, to just above 31%.",
     "p.8", "Supported", "No change; the 31% figure could be added if desired.", "Low"),
    ("C2-06", "2.2", "Ferentinos reported 99.53% on 87,848 images",
     "Ferentinos (2018) reported 99.53 % accuracy with standard classification backbones on a single large curated leaf database of 87,848 images.",
     "Ferentinos 2018", "Ferentinos 2018.pdf",
     "Quantitative", "Abstract",
     "Abstract: 87,848 images, 25 plants, 58 classes; best performance 99.53%.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-07", "2.2", "PlantDoc made the curated-to-field drop visible",
     "PlantDoc (Singh et al. 2020) was assembled specifically to represent in-the-wild conditions, and it made the drop visible.",
     "Singh et al. 2020",
     "Singh et al. (2020) - PlantDoc A Dataset for Visual Plant Disease.pdf",
     "Attribution", "Full text",
     "Training on controlled dataset (PlantVillage - PVD) gives poor performance on real world images; PlantDoc contains 2,598 non-lab images.",
     "p.3", "Supported", "No change.", "Low"),
    ("C2-08", "2.2", "Barbedo showed size and variety both limit learning",
     "Barbedo (2016, 2018) showed that both the size and the variety of the training set limit what a deep model can learn.",
     "Barbedo 2016; Barbedo 2018",
     "Barbedo et. al.pdf; Barbedo 2018 et al.pdf",
     "Attribution", "Abstract",
     "2018 abstract: 'investigates how the size and variety of the datasets impact the effectiveness of deep learning'.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-09", "2.2", "The curated-vs-field conclusion is widely accepted",
     "The conclusion is now widely accepted: accuracy on a curated dataset says little about how a deployed system will perform.",
     "None", "", "Generalisation / uncited", "Not applicable",
     "No citation is attached to 'widely accepted'.",
     "§2.2", "Needs source",
     "Cite Mohanty, PlantDoc and Barbedo here, or soften to 'the studies above show'.",
     "High"),
    ("C2-10", "2.2", "Plant-disease datasets were mostly scraped",
     "The datasets that made classification feasible were also mostly scraped from the web.",
     "None", "", "Generalisation / uncited", "Not applicable",
     "No citation; the claim is supported later in §2.6 rather than here.",
     "§2.2", "Needs source",
     "Add a forward citation (Northcutt 2021; Barz and Denzler 2020) or move the point to §2.6.",
     "Medium"),
    # ---------------- 2.3
    ("C2-11", "2.3", "Two severity definitions are common",
     "Severity has to be defined before it can be measured, and the literature does not use a single definition. Two are common.",
     "None", "", "Definition / uncited", "Not applicable",
     "No citation for the two-definition claim.",
     "§2.3", "Needs source",
     "Cite Bock et al. (2020) and/or Chiang and Bock (2021).",
     "High"),
    ("C2-12", "2.3", "Wang classified severity stages",
     "Wang et al. (2017) showed that deep networks can classify disease severity into ordinal stages on controlled PlantVillage images.",
     "Wang et al. 2017", "Wang et al.pdf",
     "Attribution", "Abstract",
     "Abstract: apple black rot images annotated with four severity stages; VGG16 accuracy 90.4%.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-13", "2.3", "Wiesner-Hanks detected disease at millimetre resolution",
     "Wiesner-Hanks et al. (2019) detected disease at millimetre resolution from aerial photographs.",
     "Wiesner-Hanks et al. 2019",
     "Wiesner-Hanks et al. (2019) - Millimeter-Level Plant Disease Detection From Aerial Photographs.pdf",
     "Attribution", "Full text",
     "The final model was able to accurately delineate lesions down to the millimeter level from UAV-collected images.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-14", "2.3", "Bock documents human bias/variability and the shift to sensors",
     "The most relevant review is Bock et al. (2020), who document that even trained human assessors estimate severity with substantial bias and variability, and who trace the field's shift from visual estimation towards automated, sensor-based measurement.",
     "Bock et al. 2020",
     "Bock et al. (2020) - From visual estimates to fully automated sensor-based.pdf",
     "Attribution / review", "Full text",
     "The review discusses systematic and constant bias, rater variability, and the move from visual estimates to sensor-based measurement.",
     "pp.1, 3, 5", "Supported",
     "No change. 'Most relevant review' is the author's judgement; acceptable.",
     "Low"),
    ("C2-15", "2.3", "Field and mobile capture show deployment differs from training",
     "Work on field capture (Fuentes et al. 2017) and mobile capture (Johannes et al. 2017) makes the same point: deployment conditions are not training conditions.",
     "Fuentes et al. 2017; Johannes et al. 2017",
     "Fuentes et al. (2017) - A Robust Deep-Learning-Based Detector for Real-Time Tomato.pdf; Johannes et al.pdf",
     "Attribution", "Abstract",
     "Fuentes: images captured in-place by camera devices with various resolutions. Johannes: mobile capture devices, poor performance under real field conditions.",
     "Abstracts", "Supported", "No change.", "Low"),
    ("C2-16", "2.3", "PlantSeg is a large in-the-wild segmentation corpus",
     "PlantSeg (Wei et al. 2026) is a large in-the-wild segmentation corpus with per-pixel disease masks, uncontrolled capture and many crops.",
     "Wei et al. 2026", "Wei et al.pdf",
     "Attribution", "First page",
     "PlantSeg contains 7,774 in-the-wild diseased images with corresponding segmentation masks.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-17", "2.3", "Severity systems are usually tested on the same crops",
     "Severity systems are usually tested on the same crops they were trained on, and a gain in segmentation overlap is assumed to carry over to a gain in severity.",
     "None", "", "Generalisation / uncited", "Not applicable",
     "No citation supports 'usually tested' or the carry-over assumption.",
     "§2.3", "Needs source",
     "Cite the reviews or soften to 'much of this work'.",
     "High"),
    ("C2-18", "2.3", "Bock is the most relevant review",
     "The most relevant review is Bock et al. (2020).",
     "Bock et al. 2020",
     "Bock et al. (2020) - From visual estimates to fully automated sensor-based.pdf",
     "Author judgement", "Full text",
     "The review is relevant, but 'most relevant' is an evaluative judgement, not a source claim.",
     "p.1", "Author judgement", "Keep, or soften to 'A key review'.", "Low"),
    # ---------------- 2.4
    ("C2-19", "2.4", "Long showed a classification backbone can become a dense predictor",
     "The fully convolutional network (Long et al. 2015) showed that a classification backbone could be converted into a dense predictor.",
     "Long et al. 2015",
     "Long (2015) - Fully convolutional networks for semantic segmentation.pdf",
     "Attribution", "Abstract",
     "Abstract/title: fully convolutional networks for semantic segmentation.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-20", "2.4", "U-Net remains the default for biomedical segmentation",
     "U-Net (Ronneberger et al. 2015) added the symmetric encoder-decoder with skip connections that remains the default for biomedical segmentation and, by extension, for plants.",
     "Ronneberger et al. 2015", "Ronneberger et al.pdf",
     "Attribution / evaluative", "First page",
     "The U-Net paper introduces the architecture; 'default' is supported by later literature, e.g. TransUNet p.1: 'U-Net has become the de-facto standard'.",
     "p.1", "Partly supported",
     "Cite Chen et al. (2021) for 'de-facto standard', or soften to 'widely used'; 'by extension, for plants' needs support.",
     "Medium"),
    ("C2-21", "2.4", "V-Net applied the idea to volumetric data with a Dice objective",
     "V-Net (Milletari et al. 2016) applied the idea to volumetric data with a Dice-based objective.",
     "Milletari et al. 2016",
     "Milletari (2016) - V-Net Fully Convolutional Neural Networks for Volumetric.pdf",
     "Attribution", "Title/abstract",
     "Title: V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation; abstract mentions Dice.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-22", "2.4", "ResNet made deeper encoders trainable",
     "Deep residual learning (He et al. 2016) then provided the backbone that made deeper encoders trainable; the ResNet-50 variants used here derive from it.",
     "He et al. 2016",
     "He et al. (2016) - Deep Residual Learning for Image Recognition.pdf",
     "Attribution", "Abstract",
     "Abstract: 'Deeper neural networks are more difficult to train. We present a residual learning framework...'.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-23", "2.4", "DeepLabV3 introduced atrous convolution and ASPP",
     "DeepLabV3 (Chen et al. 2017) introduced atrous convolution and atrous spatial pyramid pooling.",
     "Chen et al. 2017",
     "Chen et al. (2017) - Rethinking Atrous Convolution for Semantic Image Segmentation.pdf",
     "Attribution / priority", "Full text",
     "The paper says it 'revisit[s] atrous convolution' and 'propose[s] to augment our previously proposed Atrous Spatial Pyramid Pooling module'. It did not introduce either.",
     "p.1", "Not supported",
     "Rewrite: 'DeepLabV3 revisited atrous convolution and augmented the atrous spatial pyramid pooling module...'.",
     "High"),
    ("C2-24", "2.4", "DeepLabV3+ added a decoder and separable convolutions",
     "DeepLabV3+ (Chen et al. 2018) added a decoder and separable convolutions.",
     "Chen et al. 2018", "Chen et al.pdf",
     "Attribution", "Abstract",
     "Title/abstract: 'Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation'.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-25", "2.4", "ViT recast recognition as sequence modelling over patches",
     "The vision transformer (Dosovitskiy et al. 2020) recast recognition as sequence modelling over image patches.",
     "Dosovitskiy et al. 2020",
     "Dosovitskiy et al. (2020) - An Image is Worth 16x16 Words Transformers.pdf",
     "Attribution", "Title/abstract",
     "Title: 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale'.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-26", "2.4", "Swin restored a hierarchical, windowed structure",
     "Swin (Liu et al. 2021) restored a hierarchical, windowed structure.",
     "Liu et al. 2021",
     "Liu et al. (2021) - Swin Transformer Hierarchical Vision Transformer using Shifted.pdf",
     "Attribution", "Title",
     "Title: 'Swin Transformer: Hierarchical Vision Transformer using Shifted Windows'.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-27", "2.4", "SegFormer uses no positional encoding and an all-MLP decoder",
     "SegFormer (Xie et al. 2021) was designed for segmentation specifically: a hierarchical transformer encoder without positional encoding, paired with a lightweight all-MLP decoder.",
     "Xie et al. 2021", "Xie et al.pdf",
     "Attribution", "First page",
     "Abstract: 'It does not need positional encoding... SegFormer avoids complex decoders... an MLP decoder'.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-28", "2.4", "SegFormer's lack of positional encoding helps when resolution or domain changes",
     "Its lack of hand-crafted positional encoding is sometimes argued to help when resolution or domain changes.",
     "Xie et al. 2021", "Xie et al.pdf",
     "Attribution", "First page",
     "SegFormer abstract: no positional encoding avoids interpolation 'when the testing resolution differs from training'. It does not claim a domain-shift benefit.",
     "p.1", "Partly supported",
     "Restrict to resolution: '...when the testing resolution differs from training'. Drop 'domain' or add a source.",
     "High"),
    ("C2-29", "2.4", "TransUNet paired transformers with U-Net decoders and was reused widely",
     "TransUNet (Chen et al. 2021) showed that transformer encoders can be paired with U-Net-style decoders, a design that has been reused widely for biological imagery.",
     "Chen et al. 2021",
     "Chen et al. (2021) - TransUNet Transformers Make Strong Encoders for Medical.pdf",
     "Attribution / evaluative", "Abstract",
     "Abstract supports the transformer-plus-U-Net design; it does not support 'reused widely'.",
     "p.1", "Partly supported",
     "Drop 'widely' or cite a review of later biological applications.",
     "Medium"),
    ("C2-30", "2.4", "ConvNeXt showed a well-tuned CNN can match transformers",
     "ConvNeXt (Liu et al. 2022) ... showed that a well-tuned convolutional network can match transformer accuracy.",
     "Liu et al. 2022",
     "Liu et al. (2022) - A ConvNet for the 2020s.pdf",
     "Attribution", "Abstract",
     "Title/abstract: a pure ConvNet can compete with transformers on recognition benchmarks.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-31", "2.4", "SAM segments arbitrary objects without task-specific training",
     "Segment Anything (Kirillov et al. 2023) reframed segmentation as a promptable task and produced a model that segments arbitrary objects without task-specific training.",
     "Kirillov et al. 2023", "Kirillov et al.pdf",
     "Attribution", "Abstract",
     "Abstract/title: promptable segmentation, zero-shot transfer, no task-specific training.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-32", "2.4", "EMSAM adapts SAM for leaf-disease segmentation",
     "EMSAM (Li et al. 2025) is a multi-scale, adapter-based adaptation of SAM for leaf-disease segmentation.",
     "Li et al. 2025", "Li et al.pdf",
     "Attribution", "Abstract",
     "Title/abstract: 'EMSAM: enhanced multi-scale segment anything model for leaf disease segmentation'; adapter-based adaptation.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-33", "2.4", "Focal and generalised Dice losses address pixel imbalance",
     "The imbalance between healthy and diseased pixels is severe, which motivates the focal loss (Lin et al. 2017) and the generalised Dice loss (Sudre et al. 2017).",
     "Lin et al. 2017; Sudre et al. 2017",
     "Lin et al. (2017) - Focal Loss for Dense Object Detection.pdf; Sudre et al. (2017) - Generalised Dice Overlap as a Deep Learning.pdf",
     "Attribution", "Abstract",
     "Focal loss focuses on hard examples; Generalised Dice targets 'highly unbalanced segmentations'.",
     "Abstracts", "Supported", "No change.", "Low"),
    ("C2-34", "2.4", "mixup has become a standard stabiliser",
     "Mixing inputs as a regulariser (Zhang et al. 2017) has also become a standard stabiliser.",
     "Zhang et al. 2017",
     "Zhang et al. (2017) - mixup Beyond Empirical Risk Minimization.pdf",
     "Attribution / evaluative", "Abstract",
     "The paper introduces mixup; 'standard' is evaluative and not stated in the source.",
     "Abstract", "Partly supported",
     "Change 'standard stabiliser' to 'a common regulariser'.",
     "Medium"),
    # ---------------- 2.5
    ("C2-35", "2.5", "Ben-David gave the foundational domain-shift theory",
     "Ben-David et al. (2009) gave the foundational theory, bounding target error in terms of source error and a divergence between the two domains.",
     "Ben-David et al. 2009",
     "Ben-David et al. (2009) - A theory of learning from different domains.pdf",
     "Attribution", "Abstract",
     "Title/abstract: 'A theory of learning from different domains'; bounds target error using source error and domain divergence.",
     "Abstract", "Supported", "'Foundational' is evaluative but widely accepted.", "Low"),
    ("C2-36", "2.5", "Adaptation methods assume unlabelled target data",
     "All of these assume access to unlabelled target data: domain-adversarial training, correlation alignment and adversarial discriminative adaptation.",
     "Ganin et al. 2015; Sun et al. 2016; Tzeng et al. 2017",
     "Ganin et al. (2015) - Domain-Adversarial Training of Neural Networks.pdf; Sun (2016) - Deep CORAL Correlation Alignment for Deep Domain.pdf; Tzeng et al. (2017) - Adversarial Discriminative Domain Adaptation.pdf",
     "Attribution", "Abstracts",
     "The three abstracts describe unsupervised/domain-adaptation settings with target data but no target labels.",
     "Abstracts", "Supported", "No change.", "Low"),
    ("C2-37", "2.5", "Hendrycks found accuracy degrades under corruption",
     "Hendrycks and Dietterich (2019) benchmarked robustness to common corruptions and found that accuracy degrades substantially under shifts that leave semantics intact.",
     "Hendrycks and Dietterich 2019",
     "Hendrycks (2019) - Benchmarking Neural Network Robustness to Common Corruptions.pdf",
     "Attribution", "Abstract",
     "Title/abstract: benchmarking robustness to common corruptions and perturbations; accuracy degrades under corruption.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-38", "2.5", "WILDS curated real-world distribution shifts",
     "WILDS (Koh et al. 2020) curated real-world distribution shifts across several domains.",
     "Koh et al. 2020",
     "Koh et al. (2020) - WILDS A Benchmark of in-the-Wild Distribution Shifts.pdf",
     "Attribution", "Title",
     "Title: 'WILDS: A Benchmark of in-the-Wild Distribution Shifts'.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-39", "2.5", "DomainBed found ERM is a hard baseline",
     "DomainBed (Gulrajani and Lopez-Paz 2020), comparing methods under a common protocol, found that plain empirical risk minimisation is a hard baseline to beat.",
     "Gulrajani and Lopez-Paz 2020",
     "Gulrajani (2020) - In Search of Lost Domain Generalization.pdf",
     "Attribution", "Abstract",
     "Abstract: when carefully implemented, empirical risk minimization shows state-of-the-art performance across all datasets.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-40", "2.5", "IRM and Group DRO need groups and do not win consistently",
     "Invariant risk minimisation (Arjovsky et al. 2019) and group distributionally robust optimisation (Sagawa et al. 2019) target worst-case performance across groups, but they require group structure and do not win consistently on realistic benchmarks.",
     "Arjovsky et al. 2019; Sagawa et al. 2019",
     "Arjovsky et al. (2019) - Invariant Risk Minimization.pdf; Sagawa et al. (2019) - Distributionally Robust Neural Networks for Group Shifts.pdf",
     "Attribution / evaluative", "Abstracts",
     "Group DRO targets worst-case group performance; IRM targets invariant predictors. DomainBed reports ERM as state-of-the-art.",
     "Abstracts; DomainBed p.1", "Supported",
     "Consider citing DomainBed in the same sentence for the 'do not win consistently' part.",
     "Low"),
    ("C2-41", "2.5", "Torralba argued datasets encode biases",
     "Torralba and Efros (2011) argued that datasets encode their own biases.",
     "Torralba and Efros 2011",
     "Torralba and Efros (2011) - Unbiased look at dataset bias.pdf",
     "Attribution", "Abstract",
     "Abstract: comparison study of dataset bias, cross-dataset generalization and closed-world assumptions.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-42", "2.5", "Recht found accuracy drops on fresh ImageNet",
     "Recht et al. (2019) showed that classifiers lose accuracy on a freshly collected ImageNet test set.",
     "Recht et al. 2019",
     "Recht et al. (2019) - Do ImageNet Classifiers Generalize to ImageNet.pdf",
     "Attribution", "Abstract",
     "Abstract: new test sets for CIFAR-10 and ImageNet; classifiers lose accuracy on the fresh sets.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-43", "2.5", "Beyer found questionable ImageNet validation labels",
     "Beyer et al. (2020) found that a fraction of ImageNet validation labels are themselves questionable.",
     "Beyer et al. 2020",
     "Beyer et al. (2020) - Are we done with ImageNet.pdf",
     "Attribution", "Abstract",
     "Abstract: re-examines ImageNet labels and finds label errors.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-44", "2.5", "Shorten catalogues standard augmentations",
     "Shorten and Khoshgoftaar (2019) catalogue the standard transformations.",
     "Shorten and Khoshgoftaar 2019",
     "Shorten (2019) - A survey on Image Data Augmentation for.pdf",
     "Attribution", "Title",
     "Title: 'A survey on Image Data Augmentation for Deep Learning'.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-45", "2.5", "Augmentation methods are correctly attributed",
     "A sequence of methods automated their selection: Cutout (DeVries and Taylor 2017), AutoAugment (Cubuk et al. 2018), RandAugment (Cubuk et al. 2020), CutMix (Yun et al. 2019) and TrivialAugment (Müller et al. 2021).",
     "DeVries and Taylor 2017; Cubuk et al. 2018; Cubuk et al. 2020; Yun et al. 2019; Müller et al. 2021",
     "DeVries (2017) - Improved Regularization of Convolutional Neural Networks with.pdf; Cubuk et al. (2018) - AutoAugment Learning Augmentation Policies from Data.pdf; Cubuk et al. (2020) - Randaugment Practical automated data augmentation with a.pdf; Yun et al. (2019) - CutMix Regularization Strategy to Train Strong Classifiers.pdf; Müller (2021) - TrivialAugment Tuning-free Yet State-of-the-Art Data Augmentation.pdf",
     "Attribution", "Titles",
     "Each title matches the method named in the sentence.",
     "p.1 of each", "Supported", "No change.", "Low"),
    ("C2-46", "2.5", "GANs could render a diseased leaf in another species' style",
     "GANs (Goodfellow et al. 2014) and unpaired image-to-image translation (Zhu et al. 2017) could in principle render a diseased leaf in the visual style of another species.",
     "Goodfellow et al. 2014; Zhu et al. 2017",
     "Goodfellow et al. (2014) - Generative Adversarial Networks.pdf; Zhu et al. (2017) - Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks.pdf",
     "Speculative", "Abstracts",
     "The sources introduce GANs and CycleGAN; neither demonstrates plant-disease rendering.",
     "Abstracts", "Speculative",
     "Keep 'could in principle' and make clear this is an inference, or add a plant-specific citation.",
     "Medium"),
    ("C2-47", "2.5", "Cross-crop performance plainly drops",
     "Cross-crop performance plainly drops.",
     "None", "", "Generalisation / uncited", "Not applicable",
     "No citation in this sentence.",
     "§2.5", "Needs source",
     "Cite PlantDoc, Mohanty and/or Barbedo, or soften.",
     "High"),
    ("C2-48", "2.5", "The literature leaves the localisation-vs-severity comparison open",
     "What the literature leaves open is whether it drops uniformly across localisation and severity, or whether the two fail in different ways.",
     "None", "", "Author synthesis", "Not applicable",
     "This is the thesis's synthesis, not a source claim.",
     "§2.5", "Author synthesis", "No change.", "Low"),
    # ---------------- 2.6
    ("C2-49", "2.6", "Public datasets are often scraped, causing duplication and label error",
     "Public plant-disease datasets are often assembled by scraping image-search results, which produces two well-documented problems.",
     "None", "", "Generalisation / uncited", "Not applicable",
     "No citation until the next sentences (Northcutt; Barz).",
     "§2.6", "Needs source",
     "Move Northcutt/Barz forward or add a general citation.",
     "Medium"),
    ("C2-50", "2.6", "Northcutt found pervasive label errors",
     "Northcutt et al. (2021) found pervasive label errors in widely used test sets, enough to change benchmark rankings.",
     "Northcutt et al. 2021",
     "Northcutt (2021) - Pervasive Label Errors in Test Sets Destabilize.pdf",
     "Attribution", "Abstract",
     "Abstract: at least 3.3% errors across 10 datasets; at least 6% of ImageNet validation set.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-51", "2.6", "Barz found accuracy drops after purging duplicates",
     "Barz and Denzler (2020) ... after removing near-duplicates from CIFAR, reported accuracies fell, and the models turned out to have been partly memorising instead of generalising.",
     "Barz and Denzler 2020",
     "Barz (2020) - Do We Train on Test Data Purging.pdf",
     "Attribution", "Full text",
     "Significant drop in classification accuracy of 9-14% on the duplicate-free test set; models memorise rather than generalise.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-52", "2.6", "Barz is the clearest precedent",
     "Their result is the clearest precedent for the claim that near-duplicates inflate random-split performance.",
     "Barz and Denzler 2020",
     "Barz (2020) - Do We Train on Test Data Purging.pdf",
     "Author judgement", "Full text",
     "The result is relevant, but 'clearest precedent' is evaluative.",
     "p.1", "Author judgement", "Soften to 'a clear precedent'.", "Low"),
    ("C2-53", "2.6", "dHash is described as surviving scaling, compression and brightness",
     "Difference hashing (dHash) reduces an image to a small binary fingerprint that survives minor scaling, compression and brightness changes.",
     "None", "", "Technical / uncited", "Not applicable",
     "No citation for the dHash description.",
     "§2.6", "Needs source",
     "Cite a perceptual-hashing source or present it as standard technique.",
     "Medium"),
    # ---------------- 2.7
    ("C2-54", "2.7", "MC dropout approximates Bayesian inference",
     "Monte-Carlo dropout (Gal and Ghahramani 2015) treats dropout at test time as approximate Bayesian inference.",
     "Gal and Ghahramani 2015",
     "Gal (2015) - Dropout as a Bayesian Approximation Representing Model.pdf",
     "Attribution", "Abstract",
     "Title/abstract: dropout as a Bayesian approximation representing model uncertainty.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-55", "2.7", "Deep ensembles use disagreement",
     "Deep ensembles (Lakshminarayanan et al. 2016) train several models and use their disagreement.",
     "Lakshminarayanan et al. 2016",
     "Lakshminarayanan (2016) - Simple and Scalable Predictive Uncertainty Estimation using.pdf",
     "Attribution", "Abstract",
     "Title/abstract: simple and scalable predictive uncertainty estimation using deep ensembles.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-56", "2.7", "MSP is a single-pass uncertainty score",
     "Cheaper single-pass scores include the maximum softmax probability (Hendrycks and Gimpel 2016).",
     "Hendrycks and Gimpel 2016",
     "Hendrycks (2016) - A Baseline for Detecting Misclassified and Out-of-Distribution.pdf",
     "Attribution", "Title",
     "Title: a baseline for detecting misclassified and out-of-distribution examples.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-57", "2.7", "Calibration is a recognised problem",
     "Calibration (Guo et al. 2017) ... supply the vocabulary for interpreting any of these scores.",
     "Guo et al. 2017",
     "Guo et al. (2017) - On Calibration of Modern Neural Networks.pdf",
     "Attribution", "Abstract",
     "Abstract: confidence calibration, predicting probabilities representative of correctness.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-58", "2.7", "Uncertainty splits into aleatoric and epistemic",
     "The separation of uncertainty into aleatoric and epistemic parts (Kendall and Gal 2017).",
     "Kendall and Gal 2017",
     "Kendall (2017) - What Uncertainties Do We Need in Bayesian.pdf",
     "Attribution", "Abstract",
     "Abstract: two major types of uncertainty, aleatoric and epistemic.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C2-59", "2.7", "Geifman formalised risk-coverage curves",
     "Geifman and El-Yaniv (2017) formalised risk-coverage curves, in which a model may abstain on the inputs it judges least reliable.",
     "Geifman and El-Yaniv 2017",
     "Geifman (2017) - Selective Classification for Deep Neural Networks.pdf",
     "Attribution", "Abstract",
     "Title/abstract: selective classification; abstention on unreliable inputs.",
     "p.1", "Supported", "No change.", "Low"),
    ("C2-60", "2.7", "Ovadia found uncertainty degrades under shift",
     "Ovadia et al. (2019) ... found that calibration and uncertainty quality degrade as the shift grows.",
     "Ovadia et al. 2019",
     "Ovadia et al. (2019) - Can You Trust Your Models Uncertainty Evaluating.pdf",
     "Attribution", "Abstract",
     "Title/abstract: evaluating predictive uncertainty under dataset shift.",
     "Abstract", "Supported", "No change.", "Low"),
    # ---------------- 2.8
    ("C2-61", "2.8", "Synthesis of the literature",
     "Three conclusions emerge from this literature...",
     "None", "", "Author synthesis", "Not applicable",
     "This is the thesis's synthesis; no single source claim.",
     "§2.8", "Author synthesis", "No change.", "Low"),
]


CH1_RES = {
    "C1-01": "Added Wei et al. (2026) citation for the 20-40% figure.",
    "C1-02": "Added architecture citations; removed the unsupported 'with high overlap' clause.",
    "C1-03": "Changed 'Most' to 'Many'; added Mohanty and Singh citations.",
    "C1-04": "Removed the unsupported 'much less attention' clause.",
    "C1-05": "Added Barbedo (2016, 2018) citation.",
    "C1-06": "Added Ben-David et al. (2009) citation.",
    "C1-07": "Added Singh, Northcutt and Barz citations.",
    "C1-08": "Added Barz and Denzler (2020) citation.",
}

CH1_ROWS = [
    ("C1-01", "1.1", "Global crop losses are 20-40%",
     "Global losses are estimated at 20-40% of potential yield.",
     "Wei et al. 2026", "Wei et al.pdf", "Quantitative", "Full text",
     "Globally, an estimated 20-40% of crop yield is lost due to plant diseases.",
     "p.1", "Supported", "Citation added.", "High"),
    ("C1-02", "1.1", "Segmentation models can outline diseased tissue",
     "Given enough labelled images of a crop, a network such as U-Net, DeepLabV3+, SegFormer or ConvNeXt can outline diseased tissue.",
     "Ronneberger et al. 2015; Chen et al. 2018; Xie et al. 2021; Liu et al. 2022",
     "Ronneberger et al.pdf; Chen et al.pdf; Xie et al.pdf; Liu et al. (2022) - A ConvNet for the 2020s.pdf",
     "Attribution", "Abstracts",
     "Each paper introduces the named architecture. The performance claim 'with high overlap' was removed because it is not supported by these papers.",
     "Abstracts", "Supported", "Citations added; performance clause removed.", "Medium"),
    ("C1-03", "1.1", "Many systems stop at detection or classification",
     "Many published systems stop at detection or classification and answer whether a leaf is diseased.",
     "Mohanty et al. 2016; Singh et al. 2020",
     "Mohanty (2016) - Using Deep Learning for Image-Based Plant Disease.pdf; Singh et al. (2020) - PlantDoc A Dataset for Visual Plant Disease.pdf",
     "Generalisation", "Abstracts",
     "Both cited papers are classification systems. 'Most' was softened to 'Many'.",
     "Abstracts", "Supported", "Softened and cited.", "High"),
    ("C1-04", "1.1", "Estimating the amount is the focus of the thesis",
     "The second part, estimating the amount, is the focus of this thesis.",
     "None", "", "Author framing", "Not applicable",
     "Replaces the unsupported claim that severity had received 'much less attention'.",
     "§1.1", "Author synthesis", "No citation needed.", "Low"),
    ("C1-05", "1.2", "Agricultural images vary between species",
     "Agricultural images vary considerably between species: leaf shape, colour, vein pattern, background and lighting all differ.",
     "Barbedo 2016, 2018", "Barbedo et. al.pdf; Barbedo 2018 et al.pdf",
     "Attribution", "Abstracts",
     "2018 abstract: 12 species with very different characteristics; 2016 review: capture and symptom variability.",
     "Abstracts", "Supported", "Citation added.", "Medium"),
    ("C1-06", "1.2", "A model faces an input-distribution shift",
     "A model trained on one group of crops and deployed on another therefore faces a shift in the input distribution.",
     "Ben-David et al. 2009", "Ben-David et al. (2009) - A theory of learning from different domains.pdf",
     "Attribution", "Abstract",
     "Theory of learning from different domains; target error bounded by source error and domain divergence.",
     "Abstract", "Supported", "Citation added.", "Low"),
    ("C1-07", "1.2", "Datasets are scraped; duplicates appear under different labels",
     "Public plant-disease datasets are often collected by scraping the web, and the same photograph may appear several times under different labels.",
     "Singh et al. 2020; Northcutt et al. 2021; Barz and Denzler 2020",
     "Singh et al. (2020) - PlantDoc A Dataset for Visual Plant Disease.pdf; Northcutt (2021) - Pervasive Label Errors in Test Sets Destabilize.pdf; Barz (2020) - Do We Train on Test Data Purging.pdf",
     "Attribution", "Abstracts",
     "PlantDoc downloaded images from the internet; Northcutt documents label errors; Barz documents near-duplicates.",
     "Abstracts", "Supported", "Citations added.", "High"),
    ("C1-08", "1.2", "Duplicates inflate accuracy through memorisation",
     "If duplicates remain, a random train/test split can place a near-copy of a test image in the training set, so the reported accuracy reflects memorisation instead of generalisation.",
     "Barz and Denzler 2020", "Barz (2020) - Do We Train on Test Data Purging.pdf",
     "Attribution", "Full text",
     "Significant drop in classification accuracy of 9-14% on the duplicate-free test set; models memorise rather than generalise.",
     "p.1", "Supported", "Citation added.", "High"),
    ("C1-09", "1.1", "Grower over- and under-estimation affects treatment",
     "A grower who overestimates severity may spray when it is not needed; one who underestimates it may delay treatment.",
     "None", "", "Author reasoning", "Not applicable",
     "Logical consequence of severity assessment; not a source claim.",
     "§1.1", "Author judgement", "No citation needed.", "Low"),
    ("C1-10", "1.1", "Estimating the affected fraction has practical value",
     "A system that could examine a photograph and estimate how much of the plant is affected would therefore have direct practical value.",
     "None", "", "Author reasoning", "Not applicable",
     "Motivation statement.", "§1.1", "Author judgement", "No citation needed.", "Low"),
    ("C1-11", "1.2", "Localisation and severity are separate questions",
     "Whether this shift harms disease localisation and whether it harms the severity estimate are separate questions.",
     "None", "", "Author framing", "Not applicable",
     "Thesis design rationale.", "§1.2", "Author synthesis", "No citation needed.", "Low"),
    ("C1-12", "1.2", "Cross-crop claims depend on duplicate removal",
     "Any claim about cross-crop generalisation therefore depends on removing duplicates first.",
     "None", "", "Author inference", "Not applicable",
     "Follows from Barz and Denzler (2020).", "§1.2", "Author synthesis", "No citation needed.", "Low"),
]


CH3_RES = {
    "C3-01": "Rewritten to match the guideline's actual claim about class imbalance and standardised evaluation.",
    "C3-03": "Split the benchmark definition (average IoU across classes) from the thesis's own implementation details.",
}
CH3_ROWS = [
    ("C3-01", "3.7", "No single overlap metric summarises segmentation quality",
     "Both are reported, not Dice alone, following the evaluation-metric guideline of Müller et al. (2022): no single overlap metric summarises segmentation quality, because each responds differently to class imbalance.",
     "Müller et al. 2022", "Müller (2022) - Towards a guideline for evaluation metrics in.pdf",
     "Attribution / guideline", "Abstract",
     "The abstract discusses class imbalance and proposes a guideline for standardised evaluation, but does not state the exact 'no single metric' sentence.",
     "Abstract", "Partly supported", "Rewritten to the guideline's actual claim.", "Medium"),
    ("C3-02", "3.7", "Boundary IoU scores the contour rather than the region",
     "Boundary metrics such as Boundary IoU (Cheng et al. 2021) score the contour, not the region.",
     "Cheng et al. 2021", "Cheng et al. (2021) - Boundary IoU Improving Object-Centric Image Segmentation Evaluation.pdf",
     "Attribution", "Abstract",
     "Boundary IoU focuses on boundary quality and computes IoU for mask pixels within a distance from the boundary contours.",
     "Abstract", "Supported", "No change.", "Low"),
    ("C3-03", "3.7", "Mean IoU follows the PlantSeg definition",
     "Mean IoU over classes is reported in-domain only, using the definition of the PlantSeg benchmark (Wei et al. 2026): each class's IoU is computed once from a confusion matrix pooled over the whole test set, and the mean is taken over every class whose union is non-zero, background included.",
     "Wei et al. 2026", "Wei et al.pdf",
     "Attribution / method", "Full text",
     "Wei et al. define mIoU as the average IoU across all classes (p.8). The paper does not state the confusion-matrix pooling, non-zero-union rule, or background inclusion.",
     "p.8", "Partly supported", "Separate the benchmark definition from the thesis's implementation.", "High"),
]

CH4_RES = {
    "C4-01": "Added Wei et al. (2026) citation to the dataset description.",
}
CH4_ROWS = [
    ("C4-01", "4.2", "PlantSeg dataset description",
     "PlantSeg is an in-the-wild dataset of plant-disease images with expert-verified pixel masks.",
     "None", "", "Attribution / uncited", "Not applicable",
     "Wei et al. (2026) p.1: 7,774 in-the-wild images with corresponding segmentation masks.",
     "p.1", "Needs source", "Cite Wei et al. (2026).", "High"),
    ("C4-02", "4.2", "The corpus contains 7,774 images and 115 categories",
     "The version used here contains 7,774 images spanning 115 plant-disease categories.",
     "Wei et al. 2026", "Wei et al.pdf", "Quantitative", "Full text",
     "Wei et al. p.2: 7,774 images across 115 disease categories.",
     "p.2", "Supported", "No change.", "Low"),
]

CH5_RES = {
    "C5-03": "Added Bock et al. (2020); changed 'accurate' to 'excellent agreement'.",
}
CH5_ROWS = [
    ("C5-01", "5.17", "Severity-accuracy indices depend on the severity range",
     "This range-dependence of severity-accuracy indices is well documented in phytopathometry (Chiang and Bock 2021).",
     "Chiang and Bock 2021", "Chiang (2021) - Understanding the ramifications of quantitative ordinal scales.pdf",
     "Attribution", "Full text",
     "Chiang and Bock p.7: accuracy and reliability based on Lin's concordance correlation depended on the range of actual severity.",
     "p.7", "Supported", "No change.", "Low"),
    ("C5-02", "5.17", "Lin introduced the concordance correlation coefficient",
     "Lin's concordance correlation coefficient (CCC), introduced by Lin (1989) and now standard in phytopathometry.",
     "Lin 1989", "Lin 1989.pdf", "Attribution", "Full text",
     "Lin 1989 p.2: 'A new reproducibility index is developed and studied... the correlation between the two readings that fall on the 45-degree line through the origin.'",
     "p.2", "Supported", "No change.", "Low"),
    ("C5-03", "5.17", "CCC above about 0.90 is treated as excellent agreement",
     "In plant pathology, CCC above roughly 0.90 is often treated as excellent agreement.",
     "Bock et al. 2020", "Bock et al. (2020) - From visual estimates to fully automated sensor-based.pdf",
     "Attribution / threshold", "Full text",
     "Bock et al. p.5: agreement (rho-c) frequently > 0.90 with standard area diagrams; this can be considered excellent agreement in measurement science.",
     "p.5", "Needs source", "Add Bock et al. (2020); change 'accurate' to 'excellent agreement'.", "High"),
]


CH6_ROWS = [
    ("C6-01", "6.2", "Objective 1: cleaned corpus",
     "A cleaned corpus was built and documented (objective 1).",
     "None", "Chapter 4", "Consistency check", "Not applicable",
     "Chapter 4 documents the duplicate removal, support filter, splits and corpus counts.",
     "Ch4", "Supported", "No action.", "Low"),
    ("C6-02", "6.2", "Objective 2: four architectures under one recipe",
     "Four architectures were compared under one recipe (objective 2).",
     "None", "Chapters 3 and 5", "Consistency check", "Not applicable",
     "Chapter 3 fixes the recipe; Chapter 5 reports the four in-domain results.",
     "Ch3, Ch5", "Supported", "No action.", "Low"),
    ("C6-03", "6.2", "Objective 3 / RQ1: localisation in-domain and under shift",
     "Localisation was measured in-domain and under crop and disease shift (objective 3, RQ1).",
     "None", "Chapter 5", "Consistency check", "Not applicable",
     "Chapter 5 reports in-domain, crop-shift and disease-shift localisation.",
     "Ch5", "Supported", "No action.", "Low"),
    ("C6-04", "6.2", "Objective 4 / RQ2: severity and mechanism",
     "Severity was measured in the same conditions and related to segmentation error (objective 4, RQ2).",
     "None", "Chapter 5", "Consistency check", "Not applicable",
     "Chapter 5 reports severity in-domain and under shift and the precision/recall mechanism.",
     "Ch5", "Supported", "No action.", "Low"),
    ("C6-05", "6.2", "Objective 5 / RQ3: augmentation and pretraining",
     "Augmentation and pretraining were then compared (objective 5, RQ3).",
     "None", "Chapter 5", "Consistency check", "Not applicable",
     "Chapter 5 reports the augmentation ablation and the pretrained-versus-scratch comparison.",
     "Ch5", "Supported", "No action.", "Low"),
    ("C6-06", "6.2", "Objective 6 / RQ4: uncertainty referral",
     "Uncertainty was evaluated as a referral signal (objective 6, RQ4).",
     "None", "Chapter 5", "Consistency check", "Not applicable",
     "Chapter 5 reports AUROC, risk-coverage and the 5%/50% review budgets.",
     "Ch5", "Supported", "No action.", "Low"),
    ("C6-07", "6.2", "The sixth objective is only partly met",
     "The first five objectives are met. The sixth is met only in part.",
     "None", "Chapter 6", "Consistency check", "Not applicable",
     "The uncertainty signal is real but moderate and uneven across crops.",
     "Ch6", "Partly supported", "No action; the qualification is appropriate.", "Low"),
]


VOR_ROWS = [
    ("V-01", "Refs", "Cubuk et al. (2019) AutoAugment",
     "Augmentation methods automated the selection, including AutoAugment (Cubuk et al. 2019).",
     "Cubuk et al. 2018 (arXiv)", "Cubuk et al. (2019) - AutoAugment...pdf",
     "Attribution", "Published PDF, p.1", "Procedure called AutoAugment to automatically search for improved data augmentation policies.",
     "p.1", "Supported", "Update year, venue and DOI to CVPR 2019.", "High",
     "Updated 2018->2019; CVPR 2019, pp. 113-123, doi:10.1109/cvpr.2019.00020."),
    ("V-02", "Refs", "Dosovitskiy et al. (2021) ViT",
     "The vision transformer recast recognition as sequence modelling over image patches.",
     "Dosovitskiy et al. 2020 (arXiv)", "Dosovitskiy et al. (2021).pdf",
     "Attribution", "Published PDF, p.1", "A pure transformer applied directly to sequences of image patches can perform very well on image classification.", 
     "p.1", "Supported", "Update year and venue to ICLR 2021.", "High",
     "Updated 2020->2021; cited as ICLR 2021."),
    ("V-03", "Refs", "Gal and Ghahramani (2016) MC dropout",
     "Monte-Carlo dropout treats dropout at test time as approximate Bayesian inference.",
     "Gal and Ghahramani 2015 (arXiv)", "Gal and Ghahramani (2016).pdf",
     "Attribution", "Published PDF, p.1", "Title and framing: dropout as a Bayesian approximation representing model uncertainty.",
     "p.1", "Supported", "Update year and venue to ICML 2016.", "High",
     "Updated 2015->2016; ICML 2016, pp. 1050-1059."),
    ("V-04", "Refs", "Ganin et al. (2016) domain-adversarial training",
     "Domain-adversarial training is part of the adaptation literature.",
     "Ganin et al. 2015 (arXiv)", "Ganin et al. (2016) - Domain-Adversarial...pdf",
     "Attribution", "Published PDF, p.1", "Title and abstract: domain-adversarial training of neural networks.",
     "p.1", "Supported", "Update year and venue to JMLR 2016.", "High",
     "Updated 2015->2016; JMLR 17(59), pp. 1-35."),
    ("V-05", "Refs", "Geifman and El-Yaniv (2017) risk-coverage",
     "Geifman and El-Yaniv formalised risk-coverage curves for selective prediction.",
     "Geifman and El-Yaniv 2017 (arXiv)", "Geifman and El-Yaniv (2017).pdf",
     "Attribution", "Published PDF, p.2", "We consider the alternative risk-coverage view for selective classification.",
     "p.2", "Supported", "Update venue to NIPS 2017.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 30 (NIPS 2017)."),
    ("V-06", "Refs", "Goodfellow et al. (2014) GANs",
     "GANs are one route to synthesising new appearances.",
     "Goodfellow et al. 2014 (arXiv)", "Goodfellow et al. (2014).pdf",
     "Attribution", "Published PDF, p.1", "A framework for estimating generative models via an adversarial process.",
     "p.1", "Supported", "Update venue to NIPS 2014.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 27 (NIPS 2014)."),
    ("V-07", "Refs", "Gulrajani and Lopez-Paz (2021) DomainBed",
     "DomainBed found that plain ERM is a hard baseline to beat.",
     "Gulrajani and Lopez-Paz 2020 (arXiv)", "Gulrajani and Lopez-Paz (2021).pdf",
     "Empirical finding", "Published PDF, p.1", "When carefully implemented and tuned, ERM outperforms the state-of-the-art in terms of average performance.",
     "p.1", "Supported", "Update year and venue to ICLR 2021.", "High",
     "Updated 2020->2021; cited as ICLR 2021."),
    ("V-08", "Refs", "Guo et al. (2017) calibration",
     "Calibration supplies the vocabulary for interpreting uncertainty scores.",
     "Guo et al. 2017 (arXiv)", "Guo et al. (2017).pdf",
     "Attribution", "Published PDF, p.1", "Confidence calibration; temperature scaling is effective at calibrating predictions.",
     "p.1", "Supported", "Update venue to ICML 2017.", "Medium",
     "ICML 2017, pp. 1321-1330."),
    ("V-09", "Refs", "Hendrycks and Dietterich (2019) corruptions",
     "Benchmarked robustness to common corruptions; accuracy degrades under semantic-preserving shift.",
     "Hendrycks and Dietterich 2019 (arXiv)", "Hendrycks and Dietterich (2019).pdf",
     "Empirical finding", "Published PDF, pp.1-5", "ImageNet-C applies 15 common corruptions at five severities; the paper measures the corruption error and the decline in accuracy on corrupted inputs.",
     "pp.1-5", "Supported", "Update venue to ICLR 2019.", "High",
     "Cited as ICLR 2019; claim survives."),
    ("V-10", "Refs", "Hendrycks and Gimpel (2017) MSP",
     "Maximum softmax probability is a single-pass uncertainty score.",
     "Hendrycks and Gimpel 2016 (arXiv)", "Hendrycks and Gimpel (2017).pdf",
     "Attribution", "Published PDF, p.3", "A simple baseline which uses the maximum probability from the softmax label distribution.",
     "p.3", "Supported", "Update year and venue to ICLR 2017.", "High",
     "Updated 2016->2017; cited as ICLR 2017."),
    ("V-11", "Refs", "Kendall and Gal (2017) uncertainty types",
     "Uncertainty is separated into aleatoric and epistemic parts.",
     "Kendall and Gal 2017 (arXiv)", "Kendall and Gal (2017).pdf",
     "Attribution", "Published PDF, p.1", "Aleatoric uncertainty captures noise inherent in the observations; epistemic uncertainty accounts for uncertainty in the model.",
     "p.1", "Supported", "Update venue to NIPS 2017.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 30 (NIPS 2017)."),
    ("V-12", "Refs", "Koh et al. (2021) WILDS",
     "WILDS curated real-world distribution shifts across several domains.",
     "Koh et al. 2020 (arXiv)", "Koh et al. (2021) - WILDS...pdf",
     "Description", "Published PDF, p.1", "Title and abstract: a benchmark of in-the-wild distribution shifts across domains.",
     "p.1", "Supported", "Update year and venue to ICML 2021.", "High",
     "Updated 2020->2021; ICML 2021, pp. 5637-5664."),
    ("V-13", "Refs", "Lakshminarayanan et al. (2017) deep ensembles",
     "Deep ensembles train several models and use their disagreement.",
     "Lakshminarayanan et al. 2016 (arXiv)", "Lakshminarayanan et al. (2017).pdf",
     "Attribution", "Published PDF, p.1", "Simple and scalable predictive uncertainty estimation using deep ensembles.",
     "p.1", "Supported", "Update year and venue to NIPS 2017.", "High",
     "Updated 2016->2017; cited as Advances in Neural Information Processing Systems 30 (NIPS 2017)."),
    ("V-14", "Refs", "Northcutt et al. (2021) label errors",
     "Found pervasive label errors in widely used test sets, enough to change benchmark rankings.",
     "Northcutt et al. 2021 (arXiv)", "Northcutt et al. (2021).pdf",
     "Empirical finding", "Published PDF, p.1", "Label errors identified in test sets of 10 commonly used datasets; potential to affect benchmark results.",
     "p.1", "Supported", "Update venue to NeurIPS 2021 Datasets and Benchmarks.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 34 (NeurIPS 2021), Datasets and Benchmarks Track."),
    ("V-15", "Refs", "Ovadia et al. (2019) uncertainty under shift",
     "Calibration and uncertainty quality degrade as the shift grows.",
     "Ovadia et al. 2019 (arXiv)", "Ovadia et al. (2019).pdf",
     "Empirical finding", "Published PDF, p.9", "Along with accuracy, the quality of uncertainty consistently degrades with increasing dataset shift regardless of method.",
     "p.9", "Supported", "Update venue to NeurIPS 2019.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 32 (NeurIPS 2019)."),
    ("V-16", "Refs", "Recht et al. (2019) ImageNet test set",
     "Classifiers lose accuracy on a freshly collected ImageNet test set.",
     "Recht et al. 2019 (arXiv)", "Recht et al. (2019).pdf",
     "Empirical finding", "Published PDF, p.1", "Accuracy drops of 3%-15% on CIFAR-10 and 11%-14% on ImageNet.",
     "p.1", "Supported", "Update venue to ICML 2019.", "Medium",
     "ICML 2019, pp. 5389-5400."),
    ("V-17", "Refs", "Sagawa et al. (2020) group DRO",
     "Group DRO targets worst-case performance across groups and requires group structure.",
     "Sagawa et al. 2019 (arXiv)", "Sagawa et al. (2020).pdf",
     "Attribution", "Published PDF, p.1", "DRO learns models that minimise the worst-case training loss over a set of pre-defined groups.",
     "p.1", "Supported", "Update year and venue to ICLR 2020.", "High",
     "Updated 2019->2020; cited as ICLR 2020."),
    ("V-18", "Refs", "Xie et al. (2021) SegFormer",
     "Hierarchical transformer encoder without positional encoding avoids interpolation when test resolution differs.",
     "Xie et al. 2021 (arXiv)", "Xie et al. (2021).pdf",
     "Description", "Published PDF, p.1", "It does not need positional encoding, thereby avoiding the interpolation of positional codes when the testing resolution differs from training.",
     "p.1", "Supported", "Update venue to NeurIPS 2021.", "Medium",
     "Cited as Advances in Neural Information Processing Systems 34 (NeurIPS 2021)."),
    ("V-19", "Refs", "Zhang et al. (2018) mixup",
     "Mixing inputs as a regulariser is a common practice.",
     "Zhang et al. 2017 (arXiv)", "Zhang et al. (2018).pdf",
     "Attribution", "Published PDF, p.1", "mixup is a simple learning principle that improves generalisation and reduces memorisation.",
     "p.1", "Supported", "Update year and venue to ICLR 2018.", "High",
     "Updated 2017->2018; cited as ICLR 2018."),
]


def main() -> None:
    wb = Workbook()
    wb.remove(wb.active)

    # ---------------- styles
    head_fill = PatternFill("solid", fgColor="1F3864")
    head_font = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(bold=True, size=14, color="1F3864")
    small = Font(size=9, color="404040")
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    status_fill = {
        "Supported": "C6EFCE",
        "Partly supported": "FFEB9C",
        "Not supported": "FFC7CE",
        "Needs source": "FCE4D6",
        "Author judgement": "D9D9D9",
        "Speculative": "E4DFEC",
        "Author synthesis": "DDEBF7",
        "Pending": "EDEDED",
    }

    # ---------------- summary
    ws = wb.create_sheet("Summary")
    ws["A1"] = "Claim-compliance audit"
    ws["A1"].font = title_font
    ws["A2"] = "Thesis: Cross-Crop Generalisation of Deep Segmentation for Plant-Disease Localisation and Severity Estimation"
    ws["A2"].font = small
    ws["A3"] = "Audit date: 5 December 2026 | Scope: Chapters 1-6 | No thesis text was changed in the audit"
    ws["A3"].font = small
    ws["A5"] = "Standard"
    ws["A5"].font = Font(bold=True)
    ws["A6"] = ("Each claim was checked against the cited PDF in Reference Papers. "
                "Verification depth is recorded per row: Abstract, First page, Full text, or Not applicable. "
                "Ellipses in the sentence column mark omitted clauses.")
    ws["A6"].alignment = Alignment(wrap_text=True)
    ws.merge_cells("A6:F6")
    ws["A7"] = "Status is the finding at audit time; Resolution records the change applied after the audit."
    ws["A7"].font = small

    counts = {}
    for r in ROWS:
        counts[r[10]] = counts.get(r[10], 0) + 1
    ws["A8"] = "Status"
    ws["B8"] = "Count"
    ws["A8"].font = head_font; ws["B8"].font = head_font
    ws["A8"].fill = head_fill; ws["B8"].fill = head_fill
    row = 9
    for status in ["Supported", "Partly supported", "Not supported", "Needs source",
                   "Author judgement", "Speculative", "Author synthesis"]:
        ws.cell(row, 1, status)
        ws.cell(row, 2, counts.get(status, 0))
        ws.cell(row, 1).fill = PatternFill("solid", fgColor=status_fill[status])
        row += 1
    ws.cell(row, 1, "Total").font = Font(bold=True)
    ws.cell(row, 2, len(ROWS)).font = Font(bold=True)

    ch1_counts = {}
    for r in CH1_ROWS:
        ch1_counts[r[10]] = ch1_counts.get(r[10], 0) + 1
    ws.cell(row + 2, 1, "Chapter 1").font = Font(bold=True)
    ws.cell(row + 2, 2, len(CH1_ROWS)).font = Font(bold=True)
    ws.cell(row + 3, 1, "Supported").value = "Supported"
    ws.cell(row + 3, 2, ch1_counts.get("Supported", 0))
    ws.cell(row + 4, 1, "Author judgement").value = "Author judgement"
    ws.cell(row + 4, 2, ch1_counts.get("Author judgement", 0))
    ws.cell(row + 5, 1, "Author synthesis").value = "Author synthesis"
    ws.cell(row + 5, 2, ch1_counts.get("Author synthesis", 0))

    ws["D8"] = "High-priority flags"
    ws["D8"].font = head_font; ws["D8"].fill = head_fill
    ws.merge_cells("D8:M8")
    high = [r for r in ROWS if r[12] == "High"]
    for i, r in enumerate(high, start=9):
        ws.cell(i, 4, f"{r[0]} — {r[2]}")
        ws.cell(i, 4).alignment = Alignment(wrap_text=True)
        ws.merge_cells(start_row=i, start_column=4, end_row=i, end_column=13)
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 8
    ws.column_dimensions["C"].width = 3
    for col in "DEFGHIJKLM":
        ws.column_dimensions[col].width = 14
    ws.column_dimensions["D"].width = 55

    # ---------------- chapter sheet helper
    def chapter_sheet(name: str, populated: bool = False, rows=None, resolutions=None) -> None:
        rows = ROWS if rows is None else rows
        resolutions = RESOLUTIONS if resolutions is None else resolutions
        sh = wb.create_sheet(name)
        for c, h in enumerate(HEADERS, 1):
            cell = sh.cell(1, c, h)
            cell.fill = head_fill; cell.font = head_font
            cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            cell.border = border
        sh.freeze_panes = "A2"
        sh.auto_filter.ref = f"A1:N{1 if not populated else 1 + len(rows)}"
        widths = [8, 8, 38, 62, 24, 48, 18, 16, 58, 12, 18, 44, 10, 46]
        for c, w in enumerate(widths, 1):
            sh.column_dimensions[get_column_letter(c)].width = w
        if not populated:
            sh.cell(2, 1, f"{name} — not yet audited")
            sh.cell(2, 1).font = Font(italic=True, color="808080")
            sh.merge_cells("A2:N2")
            return
        for i, r in enumerate(rows, start=2):
            for c, v in enumerate(r, 1):
                cell = sh.cell(i, c, v)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                cell.border = border
                cell.font = Font(size=9)
            status = r[10]
            if status in status_fill:
                sh.cell(i, 11).fill = PatternFill("solid", fgColor=status_fill[status])
            resolution = resolutions.get(r[0], "")
            cell = sh.cell(i, 14, resolution)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border
            cell.font = Font(size=9, color="1F6E43" if resolution else "000000")
            sh.row_dimensions[i].height = 62

    chapter_sheet("Ch1 Claims", populated=True, rows=CH1_ROWS, resolutions=CH1_RES)
    chapter_sheet("Ch2 Claims", populated=True)
    chapter_sheet("Ch3 Claims", populated=True, rows=CH3_ROWS, resolutions=CH3_RES)
    chapter_sheet("Ch4 Claims", populated=True, rows=CH4_ROWS, resolutions=CH4_RES)
    chapter_sheet("Ch5 Claims", populated=True, rows=CH5_ROWS, resolutions=CH5_RES)
    chapter_sheet("Ch6 Claims", populated=True, rows=CH6_ROWS, resolutions={})
    chapter_sheet("VoR Check", populated=True, rows=VOR_ROWS,
                  resolutions={r[0]: r[13] for r in VOR_ROWS})


    # ---------------- consistency fixes
    cf = wb.create_sheet("Flow Fixes")
    cf["A1"] = "Consistency and flow fixes (A1-A9)"
    cf["A1"].font = title_font
    cf["A2"] = ("All nine were corrected on 5 December 2026. Each row states the problem, "
                "the correction and why it matters, in plain language.")
    cf["A2"].font = small
    cf.merge_cells("A2:H2")
    cf_headers = ["ID", "Area", "What was wrong", "Original wording",
                  "Correction", "Why it matters", "Where", "Status"]
    for c, h in enumerate(cf_headers, 1):
        cell = cf.cell(4, c, h)
        cell.fill = head_fill; cell.font = head_font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = border
    cf_rows = [
        ("A1", "Scope / RQ3",
         "The thesis promised a disease-shift comparison of augmentation and pretraining, but only crop-shift runs exist.",
         "RQ3: 'cross-crop and cross-disease generalisation'.",
         "RQ3 and objective 5 now say cross-crop only; a limitation records that the strategy comparisons were not repeated under disease shift.",
         "A reader would wait for a result that the experiments never produced. The honest fix is to ask only the question that was answered.",
         "1.3, 1.4, 3.2, 5.23, 6.2"),
        ("A2", "Consistency",
         "5.11 said the stronger backbone 'changed the conclusion materially'; 5.20 said the direction was unchanged.",
         "'changed the conclusion materially'.",
         "'changed the size of the effect materially'.",
         "The direction of the finding did not change; only its size did. The two sections now agree.",
         "5.11 vs 5.20"),
        ("A3", "Overclaim",
         "The thesis said every quantity or claim carried an interval, but most tables have no intervals.",
         "'Every quantity/claim carries an interval'.",
         "Headline shift estimates carry bootstrap intervals; per-crop and ablation tables report point estimates with fold spread.",
         "A blanket claim that is visibly false in the tables makes an examiner doubt the numbers that are correct.",
         "3.9, 5.1"),
        ("A4", "Number",
         "The disease-shift median R² was written as +0.23 in the limitations but +0.24 elsewhere.",
         "'median (+0.23)'.",
         "'median (+0.24)', matching the CSV value 0.2368.",
         "The same number must not appear as two different values in one thesis.",
         "5.23"),
        ("A5", "Number",
         "The text said the MC-dropout and single-pass scores agreed to three decimals; they differ by 0.001.",
         "'agreed to three decimals'.",
         "'agreed to within 0.001'.",
         "Three decimals would mean 0.697 and 0.697; the table shows 0.697 and 0.696.",
         "5.22"),
        ("A6", "Interpretation",
         "The thesis claimed 'systematic under-reporting' for ConvNeXt-B, but the E6 biases are mixed.",
         "'did not eliminate the systematic under-reporting'.",
         "Removed; replaced with 'did not close the gap entirely' / 'did not remove the remaining error'.",
         "ConvNeXt mean bias is -0.015 and median +0.012, with 4 of 9 folds negative. That is not a systematic direction.",
         "5.11, 5.20, 6.2"),
        ("A7", "Abstract",
         "The abstract said cross-crop severity was 'untested' and that the loss 'follows' segmentation error.",
         "'untested'; 'follows'.",
         "'rarely tested'; 'tracks'; 'Uncertainty gives a moderate warning'.",
         "Chapter 2 says 'rarely tested', and the thesis reports an association, not causation. The abstract now matches the body.",
         "Abstract"),
        ("A8", "Logic",
         "6.2 argued against a constant offset by saying R² went negative, which does not prove that point.",
         "'since a constant could be calibrated away; here the model's R² went negative'.",
         "Replaced with the CCC evidence: scale shift 0.97-1.12, bias coefficient 0.98-0.99, precision 0.84 to 0.64-0.70.",
         "A negative R² can have many causes. The CCC decomposition is the actual evidence that the model was unbiased but imprecise.",
         "6.2"),
        ("A9", "Interpretation",
         "Zucchini was described as over-reporting 'badly' with a bias of only +0.056.",
         "'over-reported severity badly (bias +0.056...)'.",
         "'had the highest MAE of the four (0.202) and a small positive bias (+0.056...)'.",
         "The large error was imprecision (MAE), not a large directional bias. The wording now names the right problem.",
         "5.10"),
    ]
    for i, r in enumerate(cf_rows, start=5):
        for c, v in enumerate(r, 1):
            cell = cf.cell(i, c, v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border
            cell.font = Font(size=9)
        cf.cell(i, 8).fill = PatternFill("solid", fgColor="C6EFCE")
        cf.row_dimensions[i].height = 64
    for c, w in enumerate([7, 20, 52, 40, 52, 56, 26, 10], 1):
        cf.column_dimensions[get_column_letter(c)].width = w
    cf.freeze_panes = "A5"
    cf.auto_filter.ref = f"A4:H{4 + len(cf_rows)}"


    # ---------------- severity bands
    sb = wb.create_sheet("Severity Bands")
    sb["A1"] = "Severity-stratified analysis (added 5 December 2026)"
    sb["A1"].font = title_font
    sb["A2"] = ("Severity bands on all 5,868 E8 test images (58 folds, including nine "
                "crop-and-disease folds). The clean 49-fold aggregate is in Table 5.7. "
                "Bands are ground-truth severity. Bias is predicted minus true. There are "
                "no zero-severity images.")
    sb["A2"].font = small
    sb.merge_cells("A2:J2")
    sb_headers = ["ID", "Band", "n", "GT mean", "Pred mean", "Bias", "MAE", "Dice",
                  "Dice < 0.5", "|error| >= 0.05"]
    for c, h in enumerate(sb_headers, 1):
        cell = sb.cell(4, c, h)
        cell.fill = head_fill; cell.font = head_font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = border
    sb_rows = [
        ("S1", "near-zero (<1%)", 184, 0.006, 0.043, "+0.037", 0.038, 0.307, "74.5%", "16.8%"),
        ("S2", "low (1-5%)", 1015, 0.031, 0.063, "+0.032", 0.045, 0.448, "55.4%", "17.7%"),
        ("S3", "mild (5-20%)", 2358, 0.112, 0.111, "-0.001", 0.069, 0.529, "41.1%", "46.5%"),
        ("S4", "high (>20%)", 2311, 0.430, 0.340, "-0.090", 0.158, 0.680, "21.7%", "72.4%"),
    ]
    for i, r in enumerate(sb_rows, start=5):
        for c, v in enumerate(r, 1):
            cell = sb.cell(i, c, v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border
            cell.font = Font(size=9)
    for c, w in enumerate([6, 22, 8, 10, 10, 10, 9, 9, 12, 14], 1):
        sb.column_dimensions[get_column_letter(c)].width = w
    sb.cell(10, 1, "Finding").font = Font(bold=True, color="1F3864")
    sb.cell(10, 2, ("Dice rises with severity (0.31 -> 0.68); bias switches from positive at low severity "
                    "to negative at high severity. Only 4.9% of high-severity images have Dice >= 0.90 "
                    "and error >= 0.05, so the Zucchini 0.917-Dice example is an outlier, not the norm."))
    sb.cell(10, 2).alignment = Alignment(wrap_text=True, vertical="top")
    sb.merge_cells("B10:J10")
    sb.row_dimensions[10].height = 44
    sb.cell(11, 1, "E6 check").font = Font(bold=True, color="1F3864")
    sb.cell(11, 2, ("Cross-crop arm: Dice 0.43, 0.49, 0.65, 0.71; bias +0.019, +0.042, +0.006, -0.067. "
                    "High vs low: +0.22 Dice, -0.11 bias."))
    sb.cell(11, 2).alignment = Alignment(wrap_text=True, vertical="top")
    sb.merge_cells("B11:J11")
    sb.row_dimensions[11].height = 30
    sb.cell(12, 1, "E5 check").font = Font(bold=True, color="1F3864")
    sb.cell(12, 2, ("Primary arm (5,213 eligible images): bias +0.028 at low and -0.105 at high severity; "
                    "MAE 0.041 and 0.172; regression slope 0.613; high severity more negative in 14 of 14 folds."))
    sb.cell(12, 2).alignment = Alignment(wrap_text=True, vertical="top")
    sb.merge_cells("B12:J12")
    sb.row_dimensions[12].height = 30


    # ---------------- word budget
    wb2 = wb.create_sheet("Word Budget")
    wb2["A1"] = "Word budget against the LJMU 16,000-word profile"
    wb2["A1"].font = title_font
    wb2["A2"] = ("Body only: Chapters 1-6. References, appendices, front matter, tables and captions "
                 "are excluded. The profile combines Data Analysis and Findings & Discussion.")
    wb2["A2"].font = small
    wb2.merge_cells("A2:D2")
    for c, h in enumerate(["Section", "Words", "16,000 profile", "Status"], 1):
        cell = wb2.cell(4, c, h)
        cell.fill = head_fill; cell.font = head_font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.border = border
    wb_rows = [
        ("Chapter 1 - Introduction", 1897, "1,800-2,000", "Within"),
        ("Chapter 2 - Literature Review", 4400, "4,200-4,800", "Within"),
        ("Chapter 3 - Methodology", 2737, "2,600-2,900", "Within"),
        ("Chapter 4 - Analysis", 1111, "Combined with Ch5", "Within"),
        ("Chapter 5 - Results and Discussions", 5006, "5,800-6,600 combined", "Within"),
        ("Chapter 6 - Conclusions", 848, "800-1,000", "Within"),
        ("Body total", 15999, "16,000", "Within (0.01% under)"),
    ]
    for i, r in enumerate(wb_rows, start=5):
        for c, v in enumerate(r, 1):
            cell = wb2.cell(i, c, v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = border
            cell.font = Font(size=9)
        wb2.cell(i, 4).fill = PatternFill("solid", fgColor="C6EFCE")
    for c, w in enumerate([44, 12, 26, 22], 1):
        wb2.column_dimensions[get_column_letter(c)].width = w
    wb2.cell(13, 1, "Note").font = Font(bold=True, color="1F3864")
    wb2.cell(13, 2, ("The whole document is about 18,423 paragraph words, but that figure includes front matter, "
                     "references and the appendix. LJMU counts the main body, which is 15,999 words."))
    wb2.cell(13, 2).alignment = Alignment(wrap_text=True, vertical="top")
    wb2.merge_cells("B13:D13")
    wb2.row_dimensions[13].height = 40

    # ---------------- library
    lib = wb.create_sheet("Library")
    lib["A1"] = "Reference library check"
    lib["A1"].font = title_font
    lib["A2"] = "61 cited references; all 61 have a matching PDF. The library is split into arXiv Preprint (6) and Journals and VoR (55). Superseded arXiv copies (41) cover every cited paper that has a preprint; 14 journal papers have no arXiv version. Six uncited PDFs are kept separately."
    lib["A2"].font = small
    lib.merge_cells("A2:E2")
    for c, h in enumerate(["Reference", "PDF file", "Present", "Notes"], 1):
        cell = lib.cell(4, c, h)
        cell.fill = head_fill; cell.font = head_font
    lib.cell(5, 1, "See docs/thesis/references.bib for the 61 metadata records.")
    lib.cell(5, 2, "Reference Papers/arXiv Preprint (6) + Journals and VoR (55)")
    lib.cell(5, 3, "61 / 61")
    lib.cell(5, 4, "Superseded arXiv versions (41) kept for traceability; Not cited: Cap, Divyanth, Dong, Shi, Yang, Zhao.")
    lib.column_dimensions["A"].width = 55
    lib.column_dimensions["B"].width = 55
    lib.column_dimensions["C"].width = 12
    lib.column_dimensions["D"].width = 80
    lib.cell(5, 4).alignment = Alignment(wrap_text=True)

    order = ["Summary", "Ch1 Claims", "Ch2 Claims", "Ch3 Claims", "Ch4 Claims", "Ch5 Claims", "Ch6 Claims", "VoR Check", "Flow Fixes", "Severity Bands", "Word Budget", "Library"]
    wb._sheets = [wb[name] for name in order]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"wrote {OUT}: Ch1 {len(CH1_ROWS)}, Ch2 {len(ROWS)}, Ch3 {len(CH3_ROWS)}, Ch4 {len(CH4_ROWS)}, Ch5 {len(CH5_ROWS)}, Ch6 {len(CH6_ROWS)} rows")


if __name__ == "__main__":
    main()
