# Chapter 5 — Results: In-Domain Performance

*This chapter answers RQ1 (localisation) and RQ2 (severity proxy) on crops the
model was trained on. All numbers are on the held-out test split.*

## 5.1 Localisation

All four architectures localise disease well. Foreground Dice ranges from 0.74
to 0.81 and mean IoU from 0.31 to 0.49. The ranking follows model capacity:
U-Net is weakest, then DeepLabV3+, then SegFormer, with ConvNeXt-B strongest.

## 5.2 Severity proxy

The same models estimate the severity proxy reliably, with R² between 0.65 and
0.78 and MAE between 0.055 and 0.076. The ordering again tracks capacity.

## 5.3 In-domain results

| model | foreground Dice | mIoU | MAE | R² |
|---|---|---|---|---|
| U-Net / ResNet-34 | 0.738 | 0.314 | 0.076 | 0.662 |
| DeepLabV3+ / ResNet-50 | 0.771 | 0.405 | 0.076 | 0.648 |
| SegFormer / MiT-B2 | 0.808 | 0.470 | 0.066 | 0.706 |
| ConvNeXt-B | 0.813 | 0.492 | 0.055 | 0.784 |

![Figure 5.1 — In-domain performance of the four architectures.](../figures/fig02_in_domain.png)

## 5.4 Summary

On known crops the problem is essentially solved: the models find the disease
and produce a severity proxy that tracks the truth. This is the reference point
against which the cross-crop findings in the next chapter are read. It also
establishes that any later failure is a generalisation failure, not an inability
to fit the task.
