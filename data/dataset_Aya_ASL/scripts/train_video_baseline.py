#!/usr/bin/env python3
"""Train/evaluate a small GRU video classifier on the supported 10-class subset."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ["BLOOD", "COUGH", "DIZZY", "DOCTOR", "HEADACHE", "HOSPITAL", "MEDICINE", "NURSE", "PAIN", "SICK"]
SPLITS = ("train", "validation", "test")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_rows(manifest: Path) -> tuple[dict[str, list[tuple[str, str, str]]], dict[str, int]]:
    rows = read_csv(manifest)
    selected: dict[str, list[tuple[str, str, str]]] = {split: [] for split in SPLITS}
    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    asset_labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        asset, label = row.get("asset_id", "").strip(), row.get("canonical_label", "").strip()
        split = row.get("training_split", "").strip().lower()
        eligible = row.get("training_eligible", "").strip().lower() == "true"
        if eligible and asset and label in CLASSES and split in SPLITS:
            asset_labels[asset].add(label)
            selected[split].append((asset, label, split))
            counts[split][label] += 1
    if any(len(labels) != 1 for labels in asset_labels.values()):
        raise ValueError("An asset has conflicting class labels")
    if len(asset_labels) != sum(map(len, selected.values())):
        raise ValueError("An asset occurs more than once in the selected manifests")
    for label in CLASSES:
        if counts["train"][label] < 25 or counts["validation"][label] < 5 or counts["test"][label] < 5:
            raise ValueError(f"Class {label} does not meet baseline minimum counts")
    return selected, {split: len(selected[split]) for split in SPLITS}


class VideoDataset(Dataset):
    def __init__(self, items: list[tuple[str, str, str]], preprocessed: Path, resolution: int = 64):
        self.items, self.root = items, preprocessed
        self.resolution = resolution
        self.label_to_idx = {label: i for i, label in enumerate(CLASSES)}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        asset, label, split = self.items[i]
        npz_path = self.root / split / f"{asset}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing preprocessed sequence for {asset} in {split}")
        with np.load(npz_path) as archive:
            frames = archive["frames"]
            if frames.ndim != 4 or frames.shape[0] != 16 or frames.shape[-1] != 3:
                raise ValueError(f"Unexpected RGB sequence shape for {asset}: {frames.shape}")
            tensor = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255.0)
            tensor = nn.functional.interpolate(tensor, size=(self.resolution, self.resolution),
                                               mode="bilinear", align_corners=False)
        return tensor, torch.tensor(self.label_to_idx[label], dtype=torch.long)


class FrameEncoderGRU(nn.Module):
    def __init__(self, class_count: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.temporal = nn.GRU(input_size=64, hidden_size=64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(64, class_count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = x.shape
        features = self.encoder(x.reshape(batch * steps, channels, height, width))
        _, hidden = self.temporal(features.reshape(batch, steps, -1))
        return self.head(hidden[-1])


def score(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], float]:
    model.eval()
    truth: list[int] = []
    predicted: list[int] = []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            logits = model(videos)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            truth.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    return truth, predicted, loss_sum / max(1, len(loader.dataset))


def metrics(truth: list[int], predicted: list[int]) -> dict[str, object]:
    cm = [[0 for _ in CLASSES] for _ in CLASSES]
    for actual, guess in zip(truth, predicted):
        cm[actual][guess] += 1
    per_class = {}
    f1_values, recall_values = [], []
    for i, label in enumerate(CLASSES):
        tp, actual_count = cm[i][i], sum(cm[i])
        pred_count = sum(row[i] for row in cm)
        recall = tp / actual_count if actual_count else 0.0
        precision = tp / pred_count if pred_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": actual_count, "precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)
        recall_values.append(recall)
    return {"accuracy": sum(cm[i][i] for i in range(len(CLASSES))) / max(1, len(truth)),
            "macro_f1": float(np.mean(f1_values)), "balanced_accuracy": float(np.mean(recall_values)),
            "per_class": per_class, "confusion_matrix": cm}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--preprocessed", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=64,
                        help="square input resolution; useful for controlled preprocessing ablations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.resolution < 16:
        parser.error("--epochs and --batch-size must be positive; --resolution must be at least 16")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Small batches on desktop CPUs are often slower with a large default thread pool.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    root = args.root.resolve()
    preprocessed = (args.preprocessed or root / "preprocessed").resolve()
    output = (args.output or root / "results" / "video_baseline").resolve()
    rows, _ = select_rows(root / "annotations" / "split_manifest.csv")
    missing = []
    for split in SPLITS:
        available = []
        for item in rows[split]:
            asset, _, _ = item
            if (preprocessed / split / f"{asset}.npz").is_file():
                available.append(item)
            else:
                missing.append((split, asset))
        rows[split] = available
    if missing:
        print(f"Skipping {len(missing)} assets without a successfully decoded sequence")
    for label in CLASSES:
        counts = {split: sum(item[1] == label for item in rows[split]) for split in SPLITS}
        if counts["train"] < 25 or counts["validation"] < 5 or counts["test"] < 5:
            raise ValueError(f"After preprocessing, {label} no longer meets minimum counts: {counts}")
    split_sizes = {split: len(rows[split]) for split in SPLITS}
    datasets = {split: VideoDataset(rows[split], preprocessed, args.resolution) for split in SPLITS}
    loaders = {split: DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"), num_workers=0)
               for split, ds in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FrameEncoderGRU(len(CLASSES)).to(device)
    train_counts = Counter(label for _, label, _ in rows["train"])
    weights = torch.tensor([len(rows["train"]) / (len(CLASSES) * train_counts[label]) for label in CLASSES],
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for videos, labels in loaders["train"]:
            videos, labels = videos.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(videos), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        _, _, val_loss = score(model, loaders["validation"], device)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(datasets["train"]),
                        "validation_loss": val_loss})
        print(f"epoch={epoch + 1:02d} train_loss={history[-1]['train_loss']:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("No validation checkpoint was produced")
    model.load_state_dict(best_state)
    test_truth, test_predicted, test_loss = score(model, loaders["test"], device)
    report = {"model": "FrameEncoderGRU", "classes": CLASSES, "seed": args.seed,
              "epochs_requested": args.epochs, "best_validation_loss": best_val,
              "test_loss": test_loss, "split_sizes": split_sizes,
              "preprocessing": {"frames": 16, "rgb": True,
                                "training_resolution": [args.resolution, args.resolution]},
              "metrics": metrics(test_truth, test_predicted), "history": history,
              "warning": "Small, imbalanced prototype dataset; scores are exploratory and not a claim of ASL translation quality."}
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": CLASSES, "seed": args.seed}, output / "best_model.pt")
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *CLASSES])
        for label, values in zip(CLASSES, report["metrics"]["confusion_matrix"]):
            writer.writerow([label, *values])
    print(f"test_accuracy={report['metrics']['accuracy']:.4f} macro_f1={report['metrics']['macro_f1']:.4f} "
          f"balanced_accuracy={report['metrics']['balanced_accuracy']:.4f}")
    print(f"Saved metrics and checkpoint to {output}")


if __name__ == "__main__":
    main()
