#!/usr/bin/env python
"""Validate imports and forward passes without training or downloading data."""

from __future__ import annotations

import argparse
import gc
import runpy
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.ablation_entries import BUILDERS
from models.comparison.starnet_wavelet import build_wavelet_starnet
from utils.checkpoints import load_model_checkpoint


ATTENTION_FILES = (
    "train_ADCM.py",
    "train_BAM.py",
    "train_CBAM.py",
    "train_CPAM.py",
    "train_CSAM.py",
    "train_HAM.py",
    "train_MCSA.py",
    "train_MSRA.py",
    "train_NHAM.py",
    "train_RCSSC.py",
    "train_SCACA.py",
)

MODEL_FILES = (
    "train_ConvNeXt_T.py",
    "train_ConvNeXt_S.py",
    "train_crossViT_T.py",
    "train_GFNet.py",
    "train_GhostNetV3.py",
    "train_LocAtViT_Tiny.py",
    "train_LocAtViT_Base.py",
    "train_LsNet_t.py",
    "train_LsNet_s.py",
    "train_LsNet_b.py",
    "train_MobileNetV4_S.py",
    "train_MobileOne_S0.py",
    "train_MobileOne_S1.py",
    "train_RDNet_T.py",
    "train_RepViT.py",
    "train_SHViT_S1.py",
    "train_SHViT_S2.py",
    "train_ViT5_small.py",
    "train_ViT5_Base.py",
    "train_ViT5_large.py",
)


def _forward(name, model, image):
    model.eval()
    with torch.inference_mode():
        output = model(image)
    expected = (image.shape[0], 3 if image.shape[-1] == 128 else 6)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"{name}: expected output {expected}, received {tuple(output.shape)}")
    print(f"PASS {name}: {tuple(output.shape)}")
    del model, output
    gc.collect()


def validate_dataset(dataset):
    img_size = 224 if dataset == "sbrc" else 128
    num_classes = 6 if dataset == "sbrc" else 3
    image = torch.randn(1, 3, img_size, img_size)

    for variant, (label, builder) in BUILDERS.items():
        _forward(f"{dataset}/ablation/{label}", builder(num_classes=num_classes), image)

    checkpoint_name = (
        "WMDA_StarNet_SBRC.pth" if dataset == "sbrc" else "WMDA_StarNet_SCB.pth"
    )
    checkpoint_model = BUILDERS["wmda"][1](num_classes=num_classes)
    load_model_checkpoint(
        checkpoint_model,
        ROOT / "checkpoints" / checkpoint_name,
        map_location="cpu",
        strict=True,
    )
    _forward(f"{dataset}/checkpoint/{checkpoint_name}", checkpoint_model, image)

    attention_dir = ROOT / "experiments" / dataset / "comparison" / "attention"
    for filename in ATTENTION_FILES:
        namespace = runpy.run_path(str(attention_dir / filename), run_name="release_validation")
        _forward(
            f"{dataset}/attention/{filename[6:-3]}",
            namespace["_public_build_model"](num_classes, img_size),
            image,
        )

    for wavelet in ("morlet", "bump", "gaussian", "gaussian_3rd", "haar", "mexican_hat", "shannon", "sinc"):
        _forward(
            f"{dataset}/wavelet/{wavelet}",
            build_wavelet_starnet(wavelet, num_classes),
            image,
        )

    model_dir = ROOT / "experiments" / dataset / "comparison" / "model"
    sys.path.insert(0, str(model_dir))
    try:
        for filename in MODEL_FILES:
            namespace = runpy.run_path(str(model_dir / filename), run_name="release_validation")
            builder = namespace.get("_public_build_model")
            if builder is None:
                raise RuntimeError(f"{filename} does not expose _public_build_model")
            _forward(
                f"{dataset}/model/{filename[6:-3]}",
                builder(num_classes, img_size),
                image,
            )
    finally:
        sys.path.remove(str(model_dir))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("sbrc", "scb_st_dataset4", "both"), default="both"
    )
    args = parser.parse_args()
    datasets = ("sbrc", "scb_st_dataset4") if args.dataset == "both" else (args.dataset,)
    for dataset in datasets:
        validate_dataset(dataset)
    print("Release validation completed successfully.")


if __name__ == "__main__":
    main()
