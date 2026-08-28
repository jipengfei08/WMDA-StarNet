"""Shared training pipeline for all paper experiments.

The original exploratory programs duplicated the same training loop in many
files.  This module centralizes the paper configuration so every public entry
point uses the same optimizer, scheduler, early stopping, seed and output
format.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data.sbrc_dataset import CLASS_NAMES as SBRC_CLASSES
from data.sbrc_dataset import loaddata_sbrc
from data.scb_st_dataset4 import CLASS_NAMES as SCBST4_CLASSES
from data.scb_st_dataset4 import loaddata_scbst4
from utils.early_stopping import EarlyStopper
from utils.metrics import compute_metrics, save_confusion_matrix


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DATASET_CONFIG = {
    "sbrc": {
        "display_name": "SBRC",
        "num_classes": 6,
        "class_names": list(SBRC_CLASSES),
        "img_size": 224,
        "learning_rate": 1e-3,
        "early_stopping_patience": 30,
        "default_data_dir": REPOSITORY_ROOT / "datasets" / "sbrc",
        "loader": loaddata_sbrc,
    },
    "scb_st_dataset4": {
        "display_name": "SCB-ST-Dataset4",
        "num_classes": 3,
        "class_names": list(SCBST4_CLASSES),
        "img_size": 128,
        "learning_rate": 1e-4,
        "early_stopping_patience": 20,
        "default_data_dir": REPOSITORY_ROOT / "datasets" / "scb_st_dataset4",
        "loader": loaddata_scbst4,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def _train_epoch(model, loader, criterion, optimizer, device, max_batches=None):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def _evaluate_loss(model, loader, criterion, device, max_batches=None):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        batch_size = labels.size(0)
        loss_sum += criterion(outputs, labels).item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def _predict(model, loader, device, max_batches=None):
    model.eval()
    predictions = []
    labels_all = []
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        outputs = model(images.to(device))
        predictions.extend(outputs.argmax(dim=1).cpu().tolist())
        labels_all.extend(labels.tolist())
    return predictions, labels_all


def _parser(dataset, model_name):
    config = DATASET_CONFIG[dataset]
    parser = argparse.ArgumentParser(
        description=f"Train {model_name} on {config['display_name']}."
    )
    parser.add_argument("--data-dir", type=Path, default=config["default_data_dir"])
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=config["learning_rate"])
    parser.add_argument("--img-size", type=int, default=config["img_size"])
    parser.add_argument("--patience", type=int, default=config["early_stopping_patience"])
    parser.add_argument("--scheduler-patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one train/validation/test batch and one epoch for installation checks.",
    )
    return parser


def run_experiment(
    dataset: str,
    group: str,
    model_name: str,
    build_model: Callable[[int, int], nn.Module],
) -> None:
    """Run one paper experiment using the authoritative shared configuration."""

    if dataset not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {tuple(DATASET_CONFIG)}")
    args = _parser(dataset, model_name).parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive integers.")

    config = DATASET_CONFIG[dataset]
    set_seed(args.seed)
    device = _choose_device(args.device)
    max_batches = 1 if args.smoke_test else None
    epochs = 1 if args.smoke_test else args.epochs

    train_loader, val_loader, test_loader = config["loader"](
        batch_size=args.batch_size,
        data_path=args.data_dir,
        img_size=args.img_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    model = build_model(config["num_classes"], args.img_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=args.scheduler_patience
    )
    early_stopper = EarlyStopper(
        patience=args.patience, delta=1e-4, verbose=True, restore_best_weights=True
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_dir / dataset / group / _slug(model_name) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    history = {
        "Train_Loss": [],
        "Train_Accuracy": [],
        "Validation_Loss": [],
        "Validation_Accuracy": [],
        "Epoch_Time_Seconds": [],
    }

    print("=" * 80)
    print(f"Dataset: {config['display_name']}")
    print(f"Experiment: {group}/{model_name}")
    print(f"Data directory: {args.data_dir.resolve()}")
    print(f"Device: {device}")
    print(f"Output directory: {run_dir.resolve()}")
    print("=" * 80)

    for epoch in range(epochs):
        started = time.perf_counter()
        train_loss, train_accuracy = _train_epoch(
            model, train_loader, criterion, optimizer, device, max_batches
        )
        val_loss, val_accuracy = _evaluate_loss(
            model, val_loader, criterion, device, max_batches
        )
        scheduler.step(val_loss)
        early_stopper(val_loss, model)
        elapsed = time.perf_counter() - started

        history["Train_Loss"].append(train_loss)
        history["Train_Accuracy"].append(train_accuracy)
        history["Validation_Loss"].append(val_loss)
        history["Validation_Accuracy"].append(val_accuracy)
        history["Epoch_Time_Seconds"].append(elapsed)
        print(
            f"Epoch {epoch + 1:03d}: train_loss={train_loss:.6f}, "
            f"train_acc={train_accuracy:.3f}%, val_loss={val_loss:.6f}, "
            f"val_acc={val_accuracy:.3f}%, time={elapsed:.2f}s"
        )
        if early_stopper.early_stop:
            print(f"Early stopping after epoch {epoch + 1}.")
            break

    early_stopper.load_best_model(model)
    predictions, labels = _predict(model, test_loader, device, max_batches)
    precision, recall, f1, accuracy = compute_metrics(
        predictions, labels, config["num_classes"]
    )

    checkpoint_path = run_dir / "best_model.pth"
    history_path = run_dir / "history.csv"
    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config.json"
    confusion_matrix_path = run_dir / "confusion_matrix.png"
    torch.save(model.state_dict(), checkpoint_path)
    pd.DataFrame(history).to_csv(history_path, index=False, encoding="utf-8")
    metrics = {
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "accuracy": accuracy,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    run_config = vars(args).copy()
    run_config.update({"dataset": dataset, "group": group, "model_name": model_name})
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in run_config.items()}
    config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if labels:
        save_confusion_matrix(labels, predictions, config["class_names"], confusion_matrix_path)

    print(
        f"Test: precision={precision:.7f}, recall={recall:.7f}, "
        f"F1={f1:.7f}, accuracy={accuracy * 100:.4f}%"
    )
    print(f"Artifacts saved to {run_dir.resolve()}")


__all__ = ["DATASET_CONFIG", "run_experiment", "set_seed"]
