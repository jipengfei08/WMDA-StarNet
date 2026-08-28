# Reproducibility guide

## Authoritative configuration

| Hyperparameter | SBRC | SCB-ST-Dataset4 |
|---|---:|---:|
| Maximum epochs | 500 | 500 |
| Batch size | 32 | 32 |
| Optimizer | Adam | Adam |
| Initial learning rate | 0.001 | 0.0001 |
| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |
| Scheduler factor / patience | 0.1 / 15 | 0.1 / 15 |
| Early-stopping patience | 30 | 20 |
| Early-stopping delta | 0.0001 | 0.0001 |
| Loss | Cross entropy | Cross entropy |
| Input size | 224 × 224 | 128 × 128 |
| Classes | 6 | 3 |
| Random seed | 2021 | 2021 |

All experiment entries delegate to `experiments/_common.py`; command-line
arguments override these defaults and are written to each run's `config.json`.

## Fixed data splits

- SBRC uses `datasets/sbrc/splits.csv`: 3,886 train, 486 validation, 486 test.
- SCB-ST-Dataset4 uses `splits/scb_st_dataset4_seed2021.csv`: 14,797 train,
  1,850 validation, 1,850 test.

The manifests are authoritative. Train, validation, and test use independent
dataset objects, so augmentation is applied only to training samples.

## Training outputs

Each run creates an isolated timestamped directory:

```text
outputs/<dataset>/<group>/<model>/<timestamp>/
├── best_model.pth
├── config.json
├── confusion_matrix.png
├── history.csv
└── metrics.json
```

The directory is ignored by Git and cannot overwrite another model's result.

## Environment

The manuscript experiments used Python 3.12.11, PyTorch 2.5.1, torchvision
0.20.1, CUDA 12.1, and an NVIDIA RTX 3090. Deterministic CuDNN mode is enabled.
Exact equality across operating systems or GPU architectures is not guaranteed,
but the data membership and experiment settings are fixed.

## Validation

Run architecture-only forward checks without downloading either dataset:

```bash
python scripts/validate_release.py --dataset both
```

This command also strict-loads and forwards both bundled WMDA-StarNet
checkpoints. To validate manifest membership and decode every dataset image:

```bash
python scripts/validate_datasets.py --dataset both --verify-images
```

Run a one-batch end-to-end installation check after setting up a dataset:

```bash
python experiments/sbrc/ablation/train_WMDA.py --smoke-test --device cpu
```

## Compatibility fixes in the release

- independent transforms replace shared `random_split` dataset objects;
- best weights are deep-copied for early stopping;
- model-specific output directories prevent checkpoint overwrites;
- ViT5 rotary embeddings are device-agnostic instead of forcing CUDA;
- legacy checkpoint keys (`eca`, `spatial_att`) are mapped to `wca`, `msa`;
- wavelet functions match the original experiment definitions;
- SCACA pads/crops feature maps so its 7×7 windows support 128-pixel inputs.
