#!/usr/bin/env python
"""Create the fixed SBRC 80/10/10 split manifest used by the release."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.sbrc_dataset import CLASS_NAMES, SBRCDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "sbrc")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.data_dir / "splits.csv"
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} already exists; pass --overwrite to replace it.")

    samples = SBRCDataset.collect_samples(args.data_dir)
    count = len(samples)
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

    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("relative_path", "class_name", "split")
        )
        writer.writeheader()
        for index, (image_path, label) in enumerate(samples):
            writer.writerow(
                {
                    "relative_path": Path(image_path).relative_to(args.data_dir).as_posix(),
                    "class_name": CLASS_NAMES[label],
                    "split": assignments[index],
                }
            )
    print(
        f"Wrote {output}: train={train_count}, val={count - train_count - test_count}, "
        f"test={test_count}, seed={args.seed}"
    )


if __name__ == "__main__":
    main()
