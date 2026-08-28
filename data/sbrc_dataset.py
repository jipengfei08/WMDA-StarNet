"""SBRC dataset loader used by all public experiments.

The public release accepts either ``datasets/sbrc/{train,val,test}/<class>``
or an unsplit ``datasets/sbrc/<class>`` directory.  For an unsplit directory,
the paper's deterministic 80/10/10 split is generated with seed 2021.
Separate dataset instances prevent validation transforms from overwriting
training augmentation, a bug in the original exploratory scripts.
"""

from __future__ import annotations

import os
import csv
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CLASS_NAMES = (
    "Listening",
    "Lowering Head",
    "Others",
    "Touching Face",
    "Using Phone",
    "Whispering",
)
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class SBRCDataset(Dataset):
    """Image dataset with an explicit, immutable sample list."""

    def __init__(self, root_dir, transform=None, samples=None):
        self.root_dir = str(root_dir)
        self.transform = transform
        self.class_to_idx = dict(CLASS_TO_IDX)
        self.samples = list(samples) if samples is not None else self.collect_samples(root_dir)

    @staticmethod
    def collect_samples(root_dir) -> list[tuple[str, int]]:
        root = Path(root_dir)
        if not root.is_dir():
            raise FileNotFoundError(
                f"SBRC dataset not found: {root}. Pass --data-dir or set SBRC_DATA_DIR."
            )
        samples = []
        for class_name in CLASS_NAMES:
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing SBRC class directory: {class_dir}")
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


# Backward-compatible name used by the original research scripts.
Aclass = SBRCDataset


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


def _split_samples(samples: Sequence[tuple[str, int]], seed: int):
    """Return the paper's deterministic 80/10/10 split."""

    sample_count = len(samples)
    train_size = int(0.8 * sample_count)
    remaining_size = sample_count - train_size
    test_size = remaining_size // 2
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(sample_count, generator=generator).tolist()
    train_indices = indices[:train_size]
    test_indices = indices[train_size : train_size + test_size]
    val_indices = indices[train_size + test_size :]
    return (
        [samples[index] for index in train_indices],
        [samples[index] for index in val_indices],
        [samples[index] for index in test_indices],
    )


def _read_split_manifest(root: Path):
    manifest = root / "splits.csv"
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
            if split not in by_split:
                raise ValueError(f"Unknown split {split!r} in {manifest}")
            if class_name not in CLASS_TO_IDX:
                raise ValueError(f"Unknown class {class_name!r} in {manifest}")
            if relative_path in seen:
                raise ValueError(f"Duplicate path {relative_path!r} in {manifest}")
            image_path = root / Path(relative_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image not found: {image_path}")
            seen.add(relative_path)
            by_split[split].append((str(image_path), CLASS_TO_IDX[class_name]))
    return by_split


def _loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def loaddata_sbrc(
    batch_size,
    data_path=None,
    img_size=224,
    seed=2021,
    num_workers=0,
):
    """Build SBRC train/validation/test loaders."""

    root = Path(data_path or os.environ.get("SBRC_DATA_DIR", "datasets/sbrc"))
    train_tf = _train_transform(img_size)
    eval_tf = _evaluation_transform(img_size)

    manifest_splits = _read_split_manifest(root)
    if manifest_splits is not None:
        train_set = SBRCDataset(root, transform=train_tf, samples=manifest_splits["train"])
        val_set = SBRCDataset(root, transform=eval_tf, samples=manifest_splits["val"])
        test_set = SBRCDataset(root, transform=eval_tf, samples=manifest_splits["test"])
    elif all((root / split).is_dir() for split in ("train", "val", "test")):
        train_set = SBRCDataset(root / "train", transform=train_tf)
        val_set = SBRCDataset(root / "val", transform=eval_tf)
        test_set = SBRCDataset(root / "test", transform=eval_tf)
    else:
        all_samples = SBRCDataset.collect_samples(root)
        train_samples, val_samples, test_samples = _split_samples(all_samples, seed)
        train_set = SBRCDataset(root, transform=train_tf, samples=train_samples)
        val_set = SBRCDataset(root, transform=eval_tf, samples=val_samples)
        test_set = SBRCDataset(root, transform=eval_tf, samples=test_samples)

    print(f"SBRC split sizes: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return (
        _loader(train_set, batch_size, True, num_workers),
        _loader(val_set, batch_size, False, num_workers),
        _loader(test_set, batch_size, False, num_workers),
    )


def loaddata_Asbd(batch_size, data_path=None, seed=2021, img_size=224, num_workers=0):
    """Backward-compatible alias for the original SBRC scripts."""

    return loaddata_sbrc(batch_size, data_path, img_size, seed, num_workers)


__all__ = ["Aclass", "SBRCDataset", "CLASS_NAMES", "loaddata_Asbd", "loaddata_sbrc"]
