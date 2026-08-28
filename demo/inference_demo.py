#!/usr/bin/env python
"""Run WMDA-StarNet inference on one image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.sbrc_dataset import CLASS_NAMES as SBRC_CLASSES
from data.scb_st_dataset4 import CLASS_NAMES as SCBST4_CLASSES
from data.transforms import get_input_transforms
from models.variants.WMDA_starnet import build_wmda_starnet
from utils.checkpoints import load_model_checkpoint


DATASETS = {
    "sbrc": {
        "classes": list(SBRC_CLASSES),
        "img_size": 224,
        "checkpoint": ROOT / "checkpoints" / "WMDA_StarNet_SBRC.pth",
    },
    "scb_st_dataset4": {
        "classes": list(SCBST4_CLASSES),
        "img_size": 128,
        "checkpoint": ROOT / "checkpoints" / "WMDA_StarNet_SCB.pth",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an input image.")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="sbrc")
    parser.add_argument("--checkpoint", type=Path, help="Override the bundled checkpoint.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    return parser.parse_args()


def main():
    args = parse_args()
    config = DATASETS[args.dataset]
    checkpoint = args.checkpoint or config["checkpoint"]
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    device = torch.device(
        "cuda:0" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    model = build_wmda_starnet(num_classes=len(config["classes"]))
    load_model_checkpoint(model, checkpoint, map_location=device, strict=True)
    model.to(device).eval()

    with Image.open(args.image) as image:
        tensor = get_input_transforms(config["img_size"])(image.convert("RGB"))
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor.unsqueeze(0).to(device)), dim=1)[0]
    index = int(probabilities.argmax().item())
    print(f"Prediction: {config['classes'][index]}")
    print(f"Confidence: {probabilities[index].item():.6f}")


if __name__ == "__main__":
    main()
