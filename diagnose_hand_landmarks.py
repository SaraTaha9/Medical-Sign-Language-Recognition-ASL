#!/usr/bin/env python3
"""Evaluate MediaPipe Hands detection on representative dataset_Aya_ASL clips."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import DATASET_ROOT, OUTPUT_ROOT

DEFAULT_DATASET_ROOT = DATASET_ROOT
DEFAULT_DIAGNOSTICS_DIR = OUTPUT_ROOT / "diagnostics"
DEFAULT_OUTPUT_JSON = (
    DEFAULT_DIAGNOSTICS_DIR / "hand_landmark_diagnostic_report.json"
)
TARGET_CLASSES = (
    "BLOOD",
    "COUGH",
    "DIZZY",
    "DOCTOR",
    "HEADACHE",
    "HOSPITAL",
    "MEDICINE",
    "NURSE",
    "PAIN",
    "SICK",
)
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}
SUPPORTED_EXTENSIONS = {".mp4", ".webm"}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8-SIG CSV file into a list of row dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def select_representative_assets(
    manifest_rows: list[dict[str, str]],
    target_classes: tuple[str, ...],
    per_class: int = 2,
) -> list[dict[str, str]]:
    """Select up to `per_class` eligible unique assets per class, preferring train."""
    by_class: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in manifest_rows:
        if row.get("training_eligible", "").strip().lower() != "true":
            continue
        label = row.get("canonical_label", "").strip()
        asset_id = row.get("asset_id", "").strip()
        split = row.get("training_split", "").strip().lower()
        if label not in target_classes or not asset_id or split not in SPLIT_PRIORITY:
            continue
        existing = by_class[label].get(asset_id)
        if existing is None or (
            SPLIT_PRIORITY[split] < SPLIT_PRIORITY[existing["training_split"]]
        ):
            by_class[label][asset_id] = {
                "asset_id": asset_id,
                "canonical_label": label,
                "training_split": split,
                "sample_id": row.get("sample_id", "").strip(),
            }

    selected: list[dict[str, str]] = []
    for label in target_classes:
        candidates = sorted(
            by_class[label].values(),
            key=lambda item: (SPLIT_PRIORITY[item["training_split"]], item["asset_id"]),
        )
        selected.extend(candidates[:per_class])
    return selected


def resolve_video_path(
    dataset_root: Path, asset_row: dict[str, str] | None
) -> tuple[Path | None, str | None]:
    """Resolve and validate a video path from an assets.csv record."""
    if not asset_row:
        return None, "asset_id missing from annotations/assets.csv"
    rel_text = asset_row.get("relative_path", "").strip()
    if not rel_text:
        return None, "empty relative_path in annotations/assets.csv"
    rel_path = Path(rel_text)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None, f"unsafe relative_path: {rel_text}"
    full_path = (dataset_root / rel_path).resolve()
    if full_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None, f"unsupported video extension: {full_path.suffix}"
    if not full_path.is_file():
        return None, f"video file not found: {full_path}"
    return full_path, None


def decode_and_sample_sequential(
    video_path: Path, num_samples: int = 16
) -> dict[str, Any]:
    """Decode a video sequentially (no seeking) and sample `num_samples` RGB frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {"ok": False, "error": "cv2.VideoCapture failed to open video"}

    try:
        reported_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        reported_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_decoded = 0
        actual_width = reported_width
        actual_height = reported_height

        # Pass 1: count actually decodable frames sequentially without seeking.
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if total_decoded == 0:
                actual_height, actual_width = frame.shape[:2]
            total_decoded += 1
    finally:
        cap.release()

    if total_decoded == 0:
        return {
            "ok": False,
            "width": reported_width,
            "height": reported_height,
            "fps": fps,
            "decoded_frames": 0,
            "error": "0 frames decoded sequentially",
        }

    target_indices = np.linspace(0, total_decoded - 1, num=num_samples, dtype=int).tolist()
    index_counts: dict[int, int] = defaultdict(int)
    for idx in target_indices:
        index_counts[idx] += 1

    # Pass 2: read sequentially again and keep only the sampled RGB frames in memory.
    captured_by_idx: dict[int, np.ndarray] = {}
    cap2 = cv2.VideoCapture(str(video_path))
    if not cap2.isOpened():
        cap2.release()
        return {"ok": False, "error": "cv2.VideoCapture failed on second sequential pass"}

    try:
        frame_idx = 0
        max_needed_idx = max(index_counts)
        while frame_idx <= max_needed_idx:
            ret, bgr = cap2.read()
            if not ret or bgr is None:
                break
            if frame_idx in index_counts:
                captured_by_idx[frame_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_idx += 1
    finally:
        cap2.release()

    sampled_frames = [
        captured_by_idx[idx] for idx in target_indices if idx in captured_by_idx
    ]
    if not sampled_frames:
        return {
            "ok": False,
            "width": actual_width,
            "height": actual_height,
            "fps": fps,
            "decoded_frames": total_decoded,
            "error": "failed to retain sampled frames on sequential pass",
        }

    return {
        "ok": True,
        "width": actual_width,
        "height": actual_height,
        "fps": fps,
        "decoded_frames": total_decoded,
        "sampled_indices": target_indices,
        "frames_rgb": sampled_frames,
    }


def evaluate_video(
    item: dict[str, str],
    video_path: Path | None,
    resolve_error: str | None,
    hands_detector: Any,
    num_samples: int,
) -> dict[str, Any]:
    """Run sequential decoding and MediaPipe Hands evaluation for a single asset."""
    base_record: dict[str, Any] = {
        "asset_id": item["asset_id"],
        "canonical_label": item["canonical_label"],
        "training_split": item["training_split"],
        "video_path": str(video_path) if video_path else None,
    }
    if resolve_error or video_path is None:
        return {
            **base_record,
            "status": "unreadable",
            "error": resolve_error or "unresolved video path",
            "width": None,
            "height": None,
            "fps": None,
            "decoded_frames": 0,
            "sampled_frames": 0,
            "frames_with_hands": 0,
            "hand_detection_ratio": 0.0,
            "average_detected_hands": 0.0,
        }

    decoded = decode_and_sample_sequential(video_path, num_samples=num_samples)
    if not decoded["ok"]:
        return {
            **base_record,
            "status": "unreadable",
            "error": decoded["error"],
            "width": decoded.get("width"),
            "height": decoded.get("height"),
            "fps": decoded.get("fps"),
            "decoded_frames": decoded.get("decoded_frames", 0),
            "sampled_frames": 0,
            "frames_with_hands": 0,
            "hand_detection_ratio": 0.0,
            "average_detected_hands": 0.0,
        }

    frames_rgb: list[np.ndarray] = decoded["frames_rgb"]
    frames_with_hands = 0
    total_hands_detected = 0

    for rgb in frames_rgb:
        result = hands_detector.process(rgb)
        hand_count = (
            len(result.multi_hand_landmarks) if result.multi_hand_landmarks else 0
        )
        if hand_count > 0:
            frames_with_hands += 1
            total_hands_detected += hand_count

    sampled_count = len(frames_rgb)
    detection_ratio = frames_with_hands / sampled_count if sampled_count else 0.0
    avg_hands = total_hands_detected / sampled_count if sampled_count else 0.0

    return {
        **base_record,
        "status": "ok",
        "error": None,
        "width": decoded["width"],
        "height": decoded["height"],
        "fps": round(float(decoded["fps"]), 3),
        "decoded_frames": decoded["decoded_frames"],
        "sampled_frames": sampled_count,
        "frames_with_hands": frames_with_hands,
        "hand_detection_ratio": round(detection_ratio, 4),
        "average_detected_hands": round(avg_hands, 4),
    }


def summarize_results(
    records: list[dict[str, Any]], target_classes: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute overall and per-class MediaPipe Hands detection summaries."""
    per_class: dict[str, dict[str, Any]] = {}
    for label in target_classes:
        cls_rows = [r for r in records if r["canonical_label"] == label]
        ok_rows = [r for r in cls_rows if r["status"] == "ok"]
        total_sampled = sum(r["sampled_frames"] for r in ok_rows)
        total_frames_with_hands = sum(r["frames_with_hands"] for r in ok_rows)
        total_hands_sum = sum(
            r["average_detected_hands"] * r["sampled_frames"] for r in ok_rows
        )
        per_class[label] = {
            "videos_selected": len(cls_rows),
            "videos_readable": len(ok_rows),
            "videos_unreadable": len(cls_rows) - len(ok_rows),
            "total_sampled_frames": total_sampled,
            "frames_with_hands": total_frames_with_hands,
            "hand_detection_ratio": round(
                total_frames_with_hands / total_sampled, 4
            )
            if total_sampled
            else 0.0,
            "average_detected_hands": round(total_hands_sum / total_sampled, 4)
            if total_sampled
            else 0.0,
        }

    ok_all = [r for r in records if r["status"] == "ok"]
    total_sampled_all = sum(r["sampled_frames"] for r in ok_all)
    total_with_hands_all = sum(r["frames_with_hands"] for r in ok_all)
    total_hands_all = sum(
        r["average_detected_hands"] * r["sampled_frames"] for r in ok_all
    )
    overall = {
        "classes_evaluated": len(target_classes),
        "videos_selected": len(records),
        "videos_readable": len(ok_all),
        "videos_unreadable": len(records) - len(ok_all),
        "total_sampled_frames": total_sampled_all,
        "frames_with_hands": total_with_hands_all,
        "overall_hand_detection_ratio": round(
            total_with_hands_all / total_sampled_all, 4
        )
        if total_sampled_all
        else 0.0,
        "overall_average_detected_hands": round(
            total_hands_all / total_sampled_all, 4
        )
        if total_sampled_all
        else 0.0,
    }
    return overall, per_class


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--samples-per-video", type=int, default=16)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    manifest_rows = read_csv_rows(dataset_root / "annotations" / "split_manifest.csv")
    assets_by_id = {
        row["asset_id"].strip(): row
        for row in read_csv_rows(dataset_root / "annotations" / "assets.csv")
        if row.get("asset_id", "").strip()
    }

    selected = select_representative_assets(
        manifest_rows, TARGET_CLASSES, per_class=args.per_class
    )

    mp_hands = mp.solutions.hands
    records: list[dict[str, Any]] = []
    # Use static_image_mode=True because sampled frames are sparsely spaced across each clip.
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5,
    ) as hands_detector:
        for item in selected:
            video_path, resolve_err = resolve_video_path(
                dataset_root, assets_by_id.get(item["asset_id"])
            )
            record = evaluate_video(
                item,
                video_path,
                resolve_err,
                hands_detector,
                num_samples=args.samples_per_video,
            )
            records.append(record)

    overall_summary, per_class_summary = summarize_results(records, TARGET_CLASSES)

    print("=== Per-Video MediaPipe Hands Diagnostic ===")
    for r in records:
        if r["status"] == "ok":
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | split={r['training_split']:5s} | "
                f"{r['width']}x{r['height']} @ {r['fps']}fps | decoded={r['decoded_frames']:3d} | "
                f"hands_frames={r['frames_with_hands']:2d}/{r['sampled_frames']:2d} "
                f"({r['hand_detection_ratio']:.2%}) | avg_hands={r['average_detected_hands']:.2f}"
            )
        else:
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | UNREADABLE: {r['error']}"
            )

    print("\n=== Per-Class Summary ===")
    for label, s in per_class_summary.items():
        print(
            f"{label:8s} | readable={s['videos_readable']}/{s['videos_selected']} | "
            f"hands_frames={s['frames_with_hands']:2d}/{s['total_sampled_frames']:2d} "
            f"({s['hand_detection_ratio']:.2%}) | avg_hands={s['average_detected_hands']:.2f}"
        )

    print("\n=== Overall Summary ===")
    print(json.dumps(overall_summary, indent=2))

    report = {
        "dataset_root": str(dataset_root),
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "config": {
            "target_classes": list(TARGET_CLASSES),
            "per_class": args.per_class,
            "samples_per_video": args.samples_per_video,
            "static_image_mode": True,
            "max_num_hands": 2,
            "min_detection_confidence": 0.5,
        },
        "overall_summary": overall_summary,
        "per_class_summary": per_class_summary,
        "videos": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
