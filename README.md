# WMDA-StarNet

[中文说明](README_zh-CN.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Paper-reported results](docs/RESULTS.md) · [Release checklist](docs/RELEASE_CHECKLIST.md)

Official implementation of **“WMDA-StarNet: A Lightweight StarNet with Wavelet-based Multi-Scale Dual Attention for Efficient Classroom Behavior Recognition.”**

WMDA-StarNet augments the lightweight StarNet backbone with two complementary modules:

- **Wavelet Channel Attention (WCA)** uses adaptive cross-channel interaction and a learnable Morlet-wavelet activation to recalibrate channel responses.
- **Multi-Scale Spatial Attention (MSA)** combines 3 × 3, 7 × 7, and dilated 3 × 3 depthwise-separable branches through learnable fusion weights.

The repository contains the four ablation architectures, the attention/wavelet/model comparisons reported in the manuscript, pretrained WMDA-StarNet checkpoints, a unified training pipeline, fixed split manifests, and the authors' SBRC dataset.

## Highlights

- Paper-reported test accuracy: **84.77% on SBRC (412/486)** and **80.11% on SCB-ST-Dataset4 (1,482/1,850)**.
- Paper-reported WMDA-StarNet complexity: approximately **1.43 M parameters** and **0.23 GFLOPs**.
- Reproducible configuration shared by every public experiment entry.
- Separate timestamped output directories prevent checkpoints and logs from being overwritten.
- Legacy paper checkpoints are loaded through a compatibility layer and have been strict-load tested.

## Repository layout

```text
WMDA-StarNet/
├── checkpoints/                  # pretrained WMDA-StarNet weights
├── data/                         # SBRC and SCB-ST-Dataset4 loaders
├── datasets/
│   ├── sbrc/                     # public SBRC images, split manifest and data card
│   └── scb_st_dataset4/          # setup instructions only (third-party dataset)
├── demo/                         # single-image inference
├── docs/                         # results and reproducibility documentation
├── experiments/
│   ├── sbrc/
│   └── scb_st_dataset4/
│       ├── ablation/             # StarNet, WCA, MSA and WMDA
│       └── comparison/           # attention, model and wavelet comparisons
├── models/                       # reusable StarNet/attention implementations
├── scripts/                      # validation and manifest-generation utilities
├── splits/                       # fixed SCB-ST-Dataset4 split manifest
└── utils/                        # metrics, early stopping and checkpoint compatibility
```

## Installation

Python 3.11 or 3.12 is recommended. The manuscript environment used Python 3.12.11, PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1.

```bash
git clone https://github.com/jipengfei08/WMDA-StarNet.git
cd WMDA-StarNet

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA-specific PyTorch build, install the appropriate PyTorch wheel first and then install the remaining requirements. See the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Datasets

### SBRC

The Student Behavior in Real-Class (SBRC) dataset is included under `datasets/sbrc`. It contains 4,858 images in six classes:

1. Listening
2. Lowering Head
3. Others
4. Touching Face
5. Using Phone
6. Whispering

The [public SBRC split manifest](datasets/sbrc/splits.csv) contains 3,886 training, 486 validation, and 486 test images. In the class order above, the test counts are 102, 217, 63, 53, 12, and 39 in this CSV and 90, 228, 75, 48, 12, and 33 in the paper's confusion matrix. Read the [SBRC dataset card](datasets/sbrc/DATASET_CARD.md) and [data license](datasets/sbrc/DATA_LICENSE.md) before reuse.

### SCB-ST-Dataset4

SCB-ST-Dataset4 is a third-party dataset and its images are intentionally not redistributed here. Download it from the [official SCB dataset repository](https://github.com/Whiffe/SCB-dataset), then place or link the images under:

```text
datasets/scb_st_dataset4/
```

Follow the [SCB-ST-Dataset4 setup instructions](datasets/scb_st_dataset4/README.md) to use the [public split manifest](splits/scb_st_dataset4_seed2021.csv), which contains 14,797 training, 1,850 validation, and 1,850 test images. In the order hand-raising, reading, and writing, the test counts are 1,005, 596, and 249 in this CSV and 998, 585, and 267 in the paper's confusion matrix.

The headline accuracies come from the original test logs. The archived training scripts used seed 2021 and two successive PyTorch `random_split` calls, first to select training images and then to divide the remainder into test and validation sets. The committed CSVs define the public runs. The exact image membership of the original runs is still being verified.

## Train the ablation models

Run commands from the repository root. All entries accept `--help`, `--data-dir`, `--output-dir`, `--device`, `--epochs`, `--batch-size` and other common options.

```bash
# Final model on SBRC
python experiments/sbrc/ablation/train_WMDA.py

# Final model on SCB-ST-Dataset4
python experiments/scb_st_dataset4/ablation/train_WMDA.py

# Other ablation entries
python experiments/sbrc/ablation/train_starnet.py
python experiments/sbrc/ablation/train_WCA.py
python experiments/sbrc/ablation/train_MSA.py
```

Each run writes to an isolated directory:

```text
outputs/<dataset>/<group>/<model>/<timestamp>/
```

It contains `best_model.pth`, `config.json`, `history.csv`, `metrics.json` and a confusion matrix.

## Run comparison experiments

```bash
# Attention comparison
python experiments/sbrc/comparison/attention/train_CBAM.py

# Wavelet comparison
python experiments/sbrc/comparison/wavelet/train_Morlet.py

# Lightweight model comparison
python experiments/sbrc/comparison/model/train_ConvNeXt_T.py
```

Replace `sbrc` with `scb_st_dataset4` to run the corresponding experiment on SCB-ST-Dataset4. The exact methods included in the paper are listed in [docs/RESULTS.md](docs/RESULTS.md).

## Validate the release

Architecture-only checks do not require either dataset:

```bash
python scripts/validate_release.py --dataset both
```

Validate manifest membership and decode every available dataset image:

```bash
python scripts/validate_datasets.py --dataset both --verify-images
```

After installing a dataset, a one-batch end-to-end smoke test verifies loading, training, validation, checkpointing and metric export:

```bash
python experiments/sbrc/ablation/train_WMDA.py --smoke-test --device cpu
```

## Pretrained inference

```bash
python demo/inference_demo.py path/to/image.jpg --dataset sbrc
python demo/inference_demo.py path/to/image.jpg --dataset scb_st_dataset4
```

The bundled checkpoints use legacy module names from the original experiments. `utils/checkpoints.py` maps those names to the public `wca` and `msa` modules before strict loading.

## Reproducibility scope

This release provides code for all architectures and training configurations used in the manuscript. To keep the repository focused and avoid publishing large derived artifacts, it does **not** include:

- the raw plotting programs or per-epoch CSV files used for Figs. 13, 14 and 16;
- Grad-CAM visualization scripts;
- standalone parameter/FLOPs counting scripts.

The corresponding numerical results and plotting protocol, including the EMA span used in Figs. 13 and 16, are documented in [docs/RESULTS.md](docs/RESULTS.md).

## Citation

The manuscript is currently under submission. Please use the metadata in [`CITATION.cff`](CITATION.cff); publication venue, year and DOI will be added after acceptance.

## Licenses

- Source code: [MIT License](LICENSE).
- SBRC data: the terms in [`datasets/sbrc/DATA_LICENSE.md`](datasets/sbrc/DATA_LICENSE.md).
- SCB-ST-Dataset4: the original dataset authors' terms apply; no SCB images are redistributed by this repository.

## Authors

Jing-Wei Liu, Peng-Fei Ji, Yi Yin and Jia-Ming Chen (corresponding author).
