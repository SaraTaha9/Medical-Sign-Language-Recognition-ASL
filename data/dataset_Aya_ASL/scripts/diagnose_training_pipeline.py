#!/usr/bin/env python3
"""Check labels/input tensors, then test whether the baseline can memorize 20 train clips."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_video_baseline import CLASSES, FrameEncoderGRU, read_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-accuracy", type=float, default=0.95)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = read_csv(root / "annotations" / "split_manifest.csv")
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in manifest:
        if (row.get("training_eligible", "").strip().lower() != "true"
                or row.get("training_split", "").strip().lower() != "train"):
            continue
        label, asset = row.get("canonical_label", "").strip(), row.get("asset_id", "").strip()
        path = root / "preprocessed" / "train" / f"{asset}.npz"
        if label in CLASSES and asset and path.is_file():
            by_class[label].append((asset, str(path)))
    selected = []
    for label in CLASSES:
        candidates = sorted(by_class[label])
        if len(candidates) < 2:
            raise ValueError(f"Need two preprocessed train clips for {label}; found {len(candidates)}")
        selected.extend((asset, label, path) for asset, path in candidates[:2])

    images, targets, samples = [], [], []
    label_to_idx = {label: i for i, label in enumerate(CLASSES)}
    for asset, label, path in selected:
        with np.load(path) as archive:
            frames = archive["frames"]
            if frames.shape != (16, 64, 64, 3) or frames.dtype != np.uint8:
                raise ValueError(f"Unexpected input shape/dtype for {asset}: {frames.shape}/{frames.dtype}")
            if not np.isfinite(frames).all():
                raise ValueError(f"Non-finite pixels in {asset}")
            tensor = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255.0)
            tensor = nn.functional.interpolate(tensor, size=(64, 64), mode="bilinear", align_corners=False)
            images.append(tensor)
            targets.append(label_to_idx[label])
            samples.append({"asset_id": asset, "label": label})
    x = torch.stack(images)
    y = torch.tensor(targets, dtype=torch.long)
    if len(set(sample["asset_id"] for sample in samples)) != len(samples):
        raise ValueError("Duplicate asset in diagnostic subset")
    if x.shape != (20, 16, 3, 64, 64) or y.shape != (20,):
        raise ValueError(f"Unexpected batch shape: x={tuple(x.shape)}, y={tuple(y.shape)}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = x.to(device), y.to(device)
    model = FrameEncoderGRU(len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    history = []
    final_accuracy, final_loss, final_predictions = 0.0, float("inf"), []
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(x)
            eval_loss = criterion(eval_logits, y).item()
            final_predictions = eval_logits.argmax(1).cpu().tolist()
            accuracy = sum(pred == actual for pred, actual in zip(final_predictions, y.cpu().tolist())) / len(y)
        final_loss, final_accuracy = eval_loss, accuracy
        history.append({"epoch": epoch + 1, "loss": eval_loss, "accuracy": accuracy})
        if accuracy >= args.target_accuracy:
            break

    output = root / "results" / "video_baseline" / "pipeline_diagnostic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "diagnostic": "balanced 20-clip memorization check on train partition only",
        "seed": args.seed,
        "device": str(device),
        "samples": samples,
        "input_shape": list(x.shape),
        "input_dtype_after_scaling": str(x.dtype),
        "pixel_min": float(x.min().item()),
        "pixel_max": float(x.max().item()),
        "label_to_index": label_to_idx,
        "epochs_run": len(history),
        "final_loss": final_loss,
        "final_train_accuracy": final_accuracy,
        "target_accuracy": args.target_accuracy,
        "memorization_check_passed": final_accuracy >= args.target_accuracy,
        "history": history,
        "predictions": [{**sample, "predicted_label": CLASSES[pred], "correct": sample["label"] == CLASSES[pred]}
                        for sample, pred in zip(samples, final_predictions)],
        "interpretation": "This checks pipeline/model capacity on a tiny subset only; it is not a validation or test score.",
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"epochs={len(history)} train_subset_accuracy={final_accuracy:.4f} loss={final_loss:.4f}")
    print(f"passed={report['memorization_check_passed']} report={output}")


if __name__ == "__main__":
    main()
