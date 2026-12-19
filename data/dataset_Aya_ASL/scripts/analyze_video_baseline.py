#!/usr/bin/env python3
"""Inspect test-set predictions and create a contact sheet of representative errors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_video_baseline import CLASSES, SPLITS, FrameEncoderGRU, VideoDataset, metrics, read_csv, select_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--max-contact-errors-per-class", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    preprocessed = root / "preprocessed"
    output = root / "results" / "video_baseline"
    checkpoint_path = args.checkpoint or output / "best_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    rows, _ = select_rows(root / "annotations" / "split_manifest.csv")
    for split in SPLITS:
        rows[split] = [(asset, label, split) for asset, label, split in rows[split]
                       if (preprocessed / split / f"{asset}.npz").is_file()]
    dataset = VideoDataset(rows["test"], preprocessed)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FrameEncoderGRU(len(CLASSES)).to(device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    y_true, y_pred, confidence = [], [], []
    with torch.no_grad():
        for videos, labels in loader:
            probabilities = model(videos.to(device)).softmax(dim=1)
            confidences, predicted = probabilities.max(dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(predicted.cpu().tolist())
            confidence.extend(confidences.cpu().tolist())

    predictions = []
    error_counts: Counter[tuple[str, str]] = Counter()
    examples_by_true: dict[str, list[dict[str, object]]] = defaultdict(list)
    for (asset, label, split), actual_idx, predicted_idx, conf in zip(dataset.items, y_true, y_pred, confidence):
        actual, predicted = CLASSES[actual_idx], CLASSES[predicted_idx]
        row = {"asset_id": asset, "split": split, "true_label": actual, "predicted_label": predicted,
               "confidence": conf, "correct": actual == predicted}
        predictions.append(row)
        if actual != predicted:
            error_counts[(actual, predicted)] += 1
            examples_by_true[actual].append(row)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["asset_id", "split", "true_label", "predicted_label", "confidence", "correct"])
        writer.writeheader()
        writer.writerows(predictions)
    summary = {"test_examples": len(predictions), "errors": len(predictions) - sum(y == p for y, p in zip(y_true, y_pred)),
               "metrics": metrics(y_true, y_pred),
               "confusions": [{"true_label": true, "predicted_label": pred, "count": count}
                              for (true, pred), count in error_counts.most_common()],
               "interpretation": "Exploratory error analysis of this small grouped test split; not a linguistic or signer-level validation."}
    (output / "error_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    asset_rows = {row["asset_id"]: row for row in read_csv(root / "annotations" / "assets.csv")}
    selected_errors = []
    for label in CLASSES:
        selected_errors.extend(examples_by_true[label][:args.max_contact_errors_per_class])
    cards = []
    for sample in selected_errors:
        asset_id = str(sample["asset_id"])
        relative = Path(asset_rows[asset_id]["relative_path"])
        video_path = root / relative
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            continue
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count // 2))
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            continue
        thumb = cv2.resize(frame, (180, 120), interpolation=cv2.INTER_AREA)
        card = cv2.copyMakeBorder(thumb, 0, 48, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
        cv2.putText(card, f"{sample['true_label']} -> {sample['predicted_label']}", (4, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(card, asset_id, (4, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 200, 200), 1, cv2.LINE_AA)
        cards.append(card)
    if cards:
        columns = 4
        sheet_rows = []
        for start in range(0, len(cards), columns):
            group = cards[start:start + columns]
            group.extend([np.full_like(cards[0], 18) for _ in range(columns - len(group))])
            sheet_rows.append(cv2.hconcat(group))
        canvas = cv2.copyMakeBorder(cv2.vconcat(sheet_rows), 12, 12, 12, 12,
                                    cv2.BORDER_CONSTANT, value=(18, 18, 18))
        cv2.imwrite(str(output / "error_review_contact_sheet.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"test examples={len(predictions)} errors={summary['errors']}")
    print(json.dumps(summary["confusions"][:8], indent=2))
    print(f"Saved per-example predictions and error report to {output}")


if __name__ == "__main__":
    main()
