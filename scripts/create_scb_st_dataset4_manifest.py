#!/usr/bin/env python
"""Create the fixed SCB-ST-Dataset4 80/10/10 manifest used in the paper release."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.scb_st_dataset4 import CLASS_NAMES, IMAGE_SUFFIXES


def collect_images(data_dir):
    rows = []
    for image_path in sorted(data_dir.rglob("*"), key=lambda path: path.as_posix().lower()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        class_name = image_path.parent.name
        if class_name not in CLASS_NAMES:
            continue
        rows.append((image_path.relative_to(data_dir).as_posix(), class_name))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "splits" / "scb_st_dataset4_seed2021.csv"
    )
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; pass --overwrite to replace it.")

    images = collect_images(args.data_dir)
    count = len(images)
    train_count = int(0.8 * count)
    remaining = count - train_count
    test_count = remaining // 2
    generator = torch.Generator().manual_seed(args.seed)
    shuffled = torch.randperm(count, generator=generator).tolist()
    assignments = {}
    for position, index in enumerate(shuffled):
        if position < train_count:
            split = "train"
        elif position < train_count + test_count:
            split = "test"
        else:
            split = "val"
        assignments[index] = split

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("relative_path", "class_name", "split"))
        writer.writeheader()
        for index, (relative_path, class_name) in enumerate(images):
            writer.writerow(
                {
                    "relative_path": relative_path,
                    "class_name": class_name,
                    "split": assignments[index],
                }
            )
    print(
        f"Wrote {args.output}: train={train_count}, val={count - train_count - test_count}, "
        f"test={test_count}, seed={args.seed}"
    )


if __name__ == "__main__":
    main()
