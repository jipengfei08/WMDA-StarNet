#!/usr/bin/env python
"""Validate release manifests, image readability, labels and split sizes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "sbrc": {
        "classes": {
            "Listening",
            "Lowering Head",
            "Others",
            "Touching Face",
            "Using Phone",
            "Whispering",
        },
        "counts": {"train": 3886, "val": 486, "test": 486},
        "manifest": ROOT / "datasets" / "sbrc" / "splits.csv",
        "root": ROOT / "datasets" / "sbrc",
    },
    "scb_st_dataset4": {
        "classes": {"hand-raising", "reading", "writing"},
        "counts": {"train": 14797, "val": 1850, "test": 1850},
        "manifest": ROOT / "splits" / "scb_st_dataset4_seed2021.csv",
        "root": ROOT / "datasets" / "scb_st_dataset4",
    },
}


def validate(dataset: str, data_root: Path, verify_images: bool) -> None:
    config = EXPECTED[dataset]
    manifest = config["manifest"]
    counts = Counter()
    paths = set()

    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "class_name", "split"}
        if not required.issubset(reader.fieldnames or ()):
            raise RuntimeError(f"{manifest} is missing one of {sorted(required)}")
        for row in reader:
            relative_path = row["relative_path"].replace("\\", "/")
            if relative_path in paths:
                raise RuntimeError(f"Duplicate manifest path: {relative_path}")
            if row["class_name"] not in config["classes"]:
                raise RuntimeError(f"Unknown class in manifest: {row['class_name']}")
            if row["split"] not in config["counts"]:
                raise RuntimeError(f"Unknown split in manifest: {row['split']}")
            image_path = data_root / Path(relative_path)
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if verify_images:
                with Image.open(image_path) as image:
                    image.verify()
            paths.add(relative_path)
            counts[row["split"]] += 1

    if dict(counts) != config["counts"]:
        raise RuntimeError(f"{dataset}: expected {config['counts']}, received {dict(counts)}")
    print(
        f"PASS {dataset}: {len(paths)} unique files; "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("sbrc", "scb_st_dataset4", "both"), default="both"
    )
    parser.add_argument("--sbrc-dir", type=Path, default=EXPECTED["sbrc"]["root"])
    parser.add_argument(
        "--scb-st-dataset4-dir",
        type=Path,
        default=EXPECTED["scb_st_dataset4"]["root"],
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode every image in addition to checking manifest membership.",
    )
    args = parser.parse_args()

    selected = ("sbrc", "scb_st_dataset4") if args.dataset == "both" else (args.dataset,)
    roots = {
        "sbrc": args.sbrc_dir,
        "scb_st_dataset4": args.scb_st_dataset4_dir,
    }
    for dataset in selected:
        validate(dataset, roots[dataset], args.verify_images)


if __name__ == "__main__":
    main()
