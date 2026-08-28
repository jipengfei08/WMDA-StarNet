"""SCB-ST-Dataset4 loader for its official train/validation/test layout."""

from __future__ import annotations

import os
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CLASS_NAMES = ("hand-raising", "reading", "writing")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class SCBST4Dataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None, samples=None):
        self.root_dir = str(root_dir)
        self.split = split
        self.transform = transform
        self.class_to_idx = dict(CLASS_TO_IDX)
        self.samples = (
            list(samples)
            if samples is not None
            else self._collect_samples(Path(root_dir) / split)
        )

    @staticmethod
    def _collect_samples(split_dir):
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"SCB-ST-Dataset4 split not found: {split_dir}. "
                "Pass --data-dir or set SCBST4_DATA_DIR."
            )
        samples = []
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing SCB-ST-Dataset4 class directory: {class_dir}")
            for image_path in sorted(class_dir.iterdir(), key=lambda path: path.name.lower()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                    samples.append((str(image_path), CLASS_TO_IDX[class_name]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    @staticmethod
    def class_names():
        return list(CLASS_NAMES)


def _train_transform(img_size):
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
        ]
    )


def _evaluation_transform(img_size):
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor()])


def _loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _read_split_manifest(root):
    repository_manifest = Path(__file__).resolve().parents[1] / "splits" / "scb_st_dataset4_seed2021.csv"
    local_manifest = root / "splits.csv"
    manifest = local_manifest if local_manifest.is_file() else repository_manifest
    if not manifest.is_file():
        return None
    by_split = {"train": [], "val": [], "test": []}
    seen = set()
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "class_name", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{manifest} must contain columns: {sorted(required)}")
        for row in reader:
            relative_path = row["relative_path"].replace("\\", "/")
            class_name = row["class_name"]
            split = row["split"]
            if split not in by_split or class_name not in CLASS_TO_IDX:
                raise ValueError(f"Invalid row in {manifest}: {row}")
            if relative_path in seen:
                raise ValueError(f"Duplicate path {relative_path!r} in {manifest}")
            image_path = root / Path(relative_path)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Manifest image not found: {image_path}. See datasets/scb_st_dataset4/README.md."
                )
            seen.add(relative_path)
            by_split[split].append((str(image_path), CLASS_TO_IDX[class_name]))
    return by_split


def loaddata_scbst4(batch_size, data_path=None, img_size=128, num_workers=0, seed=2021):
    """Build loaders from the official pre-split SCB-ST-Dataset4 directory."""

    del seed  # Signature is shared with the SBRC loader for uniform experiment CLIs.
    root = Path(data_path or os.environ.get("SCBST4_DATA_DIR", "datasets/scb_st_dataset4"))
    manifest_splits = _read_split_manifest(root)
    if manifest_splits is None:
        train_set = SCBST4Dataset(root, "train", _train_transform(img_size))
        val_set = SCBST4Dataset(root, "val", _evaluation_transform(img_size))
        test_set = SCBST4Dataset(root, "test", _evaluation_transform(img_size))
    else:
        train_set = SCBST4Dataset(
            root, "train", _train_transform(img_size), samples=manifest_splits["train"]
        )
        val_set = SCBST4Dataset(
            root, "val", _evaluation_transform(img_size), samples=manifest_splits["val"]
        )
        test_set = SCBST4Dataset(
            root, "test", _evaluation_transform(img_size), samples=manifest_splits["test"]
        )
    print(
        "SCB-ST-Dataset4 split sizes: "
        f"train={len(train_set)}, val={len(val_set)}, test={len(test_set)}"
    )
    return (
        _loader(train_set, batch_size, True, num_workers),
        _loader(val_set, batch_size, False, num_workers),
        _loader(test_set, batch_size, False, num_workers),
    )


def loaddata_scb3(batch_size, data_path=None, img_size=128, seed=2021, num_workers=0):
    """Backward-compatible alias; new public code uses ``loaddata_scbst4``."""

    return loaddata_scbst4(batch_size, data_path, img_size, num_workers, seed)


__all__ = ["SCBST4Dataset", "CLASS_NAMES", "loaddata_scbst4", "loaddata_scb3"]
