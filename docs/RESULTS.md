# Paper-reported results

The values below are transcribed from the manuscript. They are not recomputed
when the repository is installed.

## Ablation study

### SBRC

| Method | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| StarNet | 74.95% | 72.99% | 73.40% | 80.45% |
| WCA-StarNet | 77.66% | 72.82% | 74.61% | 81.07% |
| MSA-StarNet | 79.24% | 76.11% | 77.07% | 84.16% |
| **WMDA-StarNet** | **85.31%** | **77.52%** | **80.51%** | **84.77%** |

### SCB-ST-Dataset4

| Method | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| StarNet | 69.60% | 66.78% | 67.60% | 76.92% |
| WCA-StarNet | 72.97% | 68.45% | 69.68% | 78.49% |
| MSA-StarNet | 72.96% | 70.40% | 71.42% | 79.35% |
| **WMDA-StarNet** | **73.16%** | **70.02%** | **71.03%** | **80.11%** |

## Attention comparison accuracy

| Method | Year | SBRC | SCB-ST-Dataset4 |
|---|---:|---:|---:|
| StarNet baseline | 2024 | 80.45% | 76.92% |
| +CBAM | 2018 | 82.92% | 78.43% |
| +BAM | 2018 | 83.54% | 77.14% |
| +ADCM | 2020 | 80.86% | 77.41% |
| +NHAM | 2021 | 81.07% | 79.57% |
| +HAM | 2022 | 83.74% | 78.65% |
| +MSRA | 2022 | 82.30% | 77.35% |
| +CSAM | 2023 | 82.51% | 78.65% |
| +CPAM | 2024 | 81.07% | 76.97% |
| +RCSSC | 2025 | 82.92% | 76.97% |
| +MCSA | 2026 | 82.30% | 77.14% |
| +SCACA | 2026 | 83.13% | 74.65% |
| **+WMDA (proposed)** | **2026** | **84.77%** | **80.11%** |

## Wavelet comparison

| Dataset | Variant | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| SBRC | Bump | 76.71% | 74.17% | 74.98% | 82.72% |
| SBRC | Gaussian | 76.37% | 74.66% | 74.93% | 81.89% |
| SBRC | Gaussian 3rd Derivative | 81.14% | 76.93% | 78.24% | 84.36% |
| SBRC | Haar | 77.83% | 73.96% | 75.32% | 81.89% |
| SBRC | Mexican Hat | 78.41% | 73.18% | 74.66% | 82.51% |
| SBRC | Shannon | 77.32% | 73.69% | 74.80% | 82.30% |
| SBRC | Sinc | 78.85% | 76.53% | 77.13% | 83.33% |
| SBRC | **Morlet** | **85.31%** | **77.52%** | **80.51%** | **84.77%** |
| SCB-ST-Dataset4 | Bump | 72.71% | 70.05% | 71.11% | 79.24% |
| SCB-ST-Dataset4 | Gaussian | 71.76% | 69.33% | 70.31% | 79.24% |
| SCB-ST-Dataset4 | Gaussian 3rd Derivative | 72.12% | 69.84% | 70.68% | 79.08% |
| SCB-ST-Dataset4 | Haar | 71.99% | 69.86% | 70.69% | 79.03% |
| SCB-ST-Dataset4 | Mexican Hat | 73.43% | 70.14% | 71.15% | 80.00% |
| SCB-ST-Dataset4 | Shannon | 72.82% | 70.52% | 71.43% | 79.57% |
| SCB-ST-Dataset4 | Sinc | 71.53% | 69.33% | 70.22% | 78.81% |
| SCB-ST-Dataset4 | **Morlet** | **73.16%** | **70.02%** | **71.03%** | **80.11%** |

## Model comparison

The public entries reproduce the 20 models reported in the manuscript:
CrossViT(Ti), GFNet, ConvNeXt(T), ConvNeXt(S), MobileOne(S0), MobileOne(S1),
RepViT, RDNet(Ti), GhostNetV3, MobileNetV4(S), SHViT(S1), SHViT(S2), LsNet(t),
LsNet(b), LsNet(s), LocAtViT(tiny), LocAtViT(base), ViT5(small), ViT5(base),
and ViT5(large).

## Figure policy

Figures 13, 14, and 16 in the manuscript summarize the attention, model, and
wavelet comparisons. The raw plotting programs and experiment CSV files are
intentionally not included in this release. For Figures 13 and 16, transparent
lines show raw epoch-wise values and solid lines show EMA trends with span 5.
Grad-CAM and parameter/FLOPs utility programs are also outside the public
release scope. These omissions do not affect model training or evaluation.
