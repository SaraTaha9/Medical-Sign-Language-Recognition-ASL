#!/usr/bin/env python3
"""Evaluate MediaPipe Hands tracking combined with MediaPipe Pose Tasks API."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import OUTPUT_ROOT
from diagnose_hand_landmarks import (
    DEFAULT_DATASET_ROOT,
    TARGET_CLASSES,
    read_csv_rows,
    resolve_video_path,
    select_representative_assets,
)

DEFAULT_DIAGNOSTICS_DIR = OUTPUT_ROOT / "diagnostics"
DEFAULT_OUTPUT_JSON = DEFAULT_DIAGNOSTICS_DIR / "hand_pose_diagnostic.json"
DEFAULT_POSE_MODEL_REL = Path("assets") / "pose_landmarker_lite.task"

LEFT_WRIST_INDEX = 15
RIGHT_WRIST_INDEX = 16
WRIST_VISIBILITY_THRESHOLD = 0.5
WRIST_PRESENCE_THRESHOLD = 0.5


def is_wrist_visible(
    landmark: Any,
    visibility_threshold: float = WRIST_VISIBILITY_THRESHOLD,
    presence_threshold: float = WRIST_PRESENCE_THRESHOLD,
) -> bool:
    """Return True only when a Pose wrist landmark is visible, present, and in-frame."""
    visibility = float(getattr(landmark, "visibility", 0.0) or 0.0)
    presence = float(getattr(landmark, "presence", 0.0) or 0.0)
    x = float(getattr(landmark, "x", -1.0))
    y = float(getattr(landmark, "y", -1.0))
    return (
        visibility >= visibility_threshold
        and presence >= presence_threshold
        and 0.0 <= x <= 1.0
        and 0.0 <= y <= 1.0
    )


def _empty_error_record(
    base_record: dict[str, Any], error: str, width: int | None = None,
    height: int | None = None, fps: float | None = None, duration: float = 0.0
) -> dict[str, Any]:
    return {
        **base_record,
        "status": "unreadable",
        "error": error,
        "width": width,
        "height": height,
        "fps": fps,
        "decoded_frames": 0,
        "frames_with_hands": 0,
        "frames_with_two_hands": 0,
        "frames_with_pose": 0,
        "frames_left_wrist_visible": 0,
        "frames_right_wrist_visible": 0,
        "frames_any_wrist_visible": 0,
        "frames_hand_or_wrist": 0,
        "hand_detection_ratio": 0.0,
        "two_hands_detection_ratio": 0.0,
        "pose_detection_ratio": 0.0,
        "left_wrist_visibility_ratio": 0.0,
        "right_wrist_visibility_ratio": 0.0,
        "any_wrist_visibility_ratio": 0.0,
        "combined_hand_or_wrist_ratio": 0.0,
        "processing_duration_seconds": round(duration, 4),
    }


def evaluate_video_hands_and_pose(
    item: dict[str, str],
    video_path: Path | None,
    resolve_error: str | None,
    pose_model_bytes: bytes,
) -> dict[str, Any]:
    """Decode every frame sequentially and evaluate MediaPipe Hands + Pose."""
    base_record: dict[str, Any] = {
        "asset_id": item["asset_id"],
        "canonical_label": item["canonical_label"],
        "training_split": item["training_split"],
        "video_path": str(video_path) if video_path else None,
    }
    if resolve_error or video_path is None:
        return _empty_error_record(base_record, resolve_error or "unresolved video path")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return _empty_error_record(base_record, "cv2.VideoCapture failed to open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    effective_fps = fps if fps > 0 else 30.0

    mp_hands = mp.solutions.hands
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=pose_model_bytes),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    decoded_frames = 0
    frames_with_hands = 0
    frames_with_two_hands = 0
    frames_with_pose = 0
    frames_left_wrist_visible = 0
    frames_right_wrist_visible = 0
    frames_any_wrist_visible = 0
    frames_hand_or_wrist = 0
    read_error: str | None = None
    last_timestamp_ms = -1

    start_time = time.perf_counter()
    hands_tracker = None
    pose_landmarker = None

    try:
        hands_tracker = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)

        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            if decoded_frames == 0:
                height, width = bgr.shape[:2]

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_result = hands_tracker.process(rgb)
            hand_count = (
                len(hand_result.multi_hand_landmarks)
                if hand_result.multi_hand_landmarks
                else 0
            )
            has_hand = hand_count > 0
            has_two_hands = hand_count >= 2

            timestamp_ms = int(round(decoded_frames * (1000.0 / effective_fps)))
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)

            has_pose = bool(pose_result.pose_landmarks)
            left_visible = False
            right_visible = False
            if has_pose:
                pose_lms = pose_result.pose_landmarks[0]
                if len(pose_lms) > RIGHT_WRIST_INDEX:
                    left_visible = is_wrist_visible(pose_lms[LEFT_WRIST_INDEX])
                    right_visible = is_wrist_visible(pose_lms[RIGHT_WRIST_INDEX])

            any_wrist = left_visible or right_visible
            # Track hand-or-wrist availability separately from finger landmark detection.
            hand_or_wrist = has_hand or any_wrist

            decoded_frames += 1
            if has_hand:
                frames_with_hands += 1
            if has_two_hands:
                frames_with_two_hands += 1
            if has_pose:
                frames_with_pose += 1
            if left_visible:
                frames_left_wrist_visible += 1
            if right_visible:
                frames_right_wrist_visible += 1
            if any_wrist:
                frames_any_wrist_visible += 1
            if hand_or_wrist:
                frames_hand_or_wrist += 1

    except (cv2.error, OSError, RuntimeError, ValueError) as exc:
        read_error = str(exc)
    finally:
        if hands_tracker is not None:
            hands_tracker.close()
        if pose_landmarker is not None:
            pose_landmarker.close()
        cap.release()

    duration = time.perf_counter() - start_time

    if decoded_frames == 0:
        return _empty_error_record(
            base_record,
            read_error or "0 frames decoded sequentially",
            width=width,
            height=height,
            fps=round(fps, 3),
            duration=duration,
        )

    return {
        **base_record,
        "status": "ok" if read_error is None else "partial_error",
        "error": read_error,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "decoded_frames": decoded_frames,
        "frames_with_hands": frames_with_hands,
        "frames_with_two_hands": frames_with_two_hands,
        "frames_with_pose": frames_with_pose,
        "frames_left_wrist_visible": frames_left_wrist_visible,
        "frames_right_wrist_visible": frames_right_wrist_visible,
        "frames_any_wrist_visible": frames_any_wrist_visible,
        "frames_hand_or_wrist": frames_hand_or_wrist,
        "hand_detection_ratio": round(frames_with_hands / decoded_frames, 4),
        "two_hands_detection_ratio": round(frames_with_two_hands / decoded_frames, 4),
        "pose_detection_ratio": round(frames_with_pose / decoded_frames, 4),
        "left_wrist_visibility_ratio": round(frames_left_wrist_visible / decoded_frames, 4),
        "right_wrist_visibility_ratio": round(frames_right_wrist_visible / decoded_frames, 4),
        "any_wrist_visibility_ratio": round(frames_any_wrist_visible / decoded_frames, 4),
        "combined_hand_or_wrist_ratio": round(frames_hand_or_wrist / decoded_frames, 4),
        "processing_duration_seconds": round(duration, 4),
    }


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    readable = [r for r in rows if r["decoded_frames"] > 0]
    total_frames = sum(r["decoded_frames"] for r in readable)
    hands = sum(r["frames_with_hands"] for r in readable)
    two_hands = sum(r["frames_with_two_hands"] for r in readable)
    pose = sum(r["frames_with_pose"] for r in readable)
    left_w = sum(r["frames_left_wrist_visible"] for r in readable)
    right_w = sum(r["frames_right_wrist_visible"] for r in readable)
    any_w = sum(r["frames_any_wrist_visible"] for r in readable)
    combined = sum(r["frames_hand_or_wrist"] for r in readable)
    duration = sum(r["processing_duration_seconds"] for r in rows)

    def ratio(count: int) -> float:
        return round(count / total_frames, 4) if total_frames else 0.0

    return {
        "videos_selected": len(rows),
        "videos_readable": len(readable),
        "videos_unreadable": len(rows) - len(readable),
        "total_decoded_frames": total_frames,
        "frames_with_hands": hands,
        "frames_with_two_hands": two_hands,
        "frames_with_pose": pose,
        "frames_left_wrist_visible": left_w,
        "frames_right_wrist_visible": right_w,
        "frames_any_wrist_visible": any_w,
        "frames_hand_or_wrist": combined,
        "hand_detection_ratio": ratio(hands),
        "two_hands_detection_ratio": ratio(two_hands),
        "pose_detection_ratio": ratio(pose),
        "left_wrist_visibility_ratio": ratio(left_w),
        "right_wrist_visibility_ratio": ratio(right_w),
        "any_wrist_visibility_ratio": ratio(any_w),
        "combined_hand_or_wrist_ratio": ratio(combined),
        "wrist_only_gain_ratio": round(ratio(combined) - ratio(hands), 4),
        "processing_duration_seconds": round(duration, 4),
        "effective_throughput_fps": round(total_frames / duration, 2) if duration > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--pose-model", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    pose_model_path = (args.pose_model or dataset_root / DEFAULT_POSE_MODEL_REL).resolve()
    if not pose_model_path.is_file():
        raise FileNotFoundError(f"Pose model not found: {pose_model_path}")
    pose_model_bytes = pose_model_path.read_bytes()

    manifest_rows = read_csv_rows(dataset_root / "annotations" / "split_manifest.csv")
    assets_by_id = {
        row["asset_id"].strip(): row
        for row in read_csv_rows(dataset_root / "annotations" / "assets.csv")
        if row.get("asset_id", "").strip()
    }
    selected = select_representative_assets(
        manifest_rows, TARGET_CLASSES, per_class=args.per_class
    )

    records: list[dict[str, Any]] = []
    for item in selected:
        video_path, resolve_err = resolve_video_path(
            dataset_root, assets_by_id.get(item["asset_id"])
        )
        records.append(
            evaluate_video_hands_and_pose(item, video_path, resolve_err, pose_model_bytes)
        )

    per_class_summary = {
        label: _aggregate_group([r for r in records if r["canonical_label"] == label])
        for label in TARGET_CLASSES
    }
    overall_summary = _aggregate_group(records)

    print("=== Per-Video MediaPipe Hands + Pose Diagnostic ===")
    for r in records:
        if r["decoded_frames"] > 0:
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | frames={r['decoded_frames']:3d} | "
                f"hands={r['hand_detection_ratio']:6.2%} | pose={r['pose_detection_ratio']:6.2%} | "
                f"L_wrist={r['left_wrist_visibility_ratio']:6.2%} | "
                f"R_wrist={r['right_wrist_visibility_ratio']:6.2%} | "
                f"hand_or_wrist={r['combined_hand_or_wrist_ratio']:6.2%} | "
                f"time={r['processing_duration_seconds']:.2f}s"
            )
        else:
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | UNREADABLE: {r['error']}"
            )

    print("\n=== Per-Class Summary (Hands + Pose) ===")
    for label, s in per_class_summary.items():
        print(
            f"{label:8s} | frames={s['total_decoded_frames']:3d} | "
            f"hands={s['hand_detection_ratio']:6.2%} | pose={s['pose_detection_ratio']:6.2%} | "
            f"L_wrist={s['left_wrist_visibility_ratio']:6.2%} | "
            f"R_wrist={s['right_wrist_visibility_ratio']:6.2%} | "
            f"hand_or_wrist={s['combined_hand_or_wrist_ratio']:6.2%} "
            f"(+{s['wrist_only_gain_ratio']:.2%}) | time={s['processing_duration_seconds']:.2f}s"
        )

    print("\n=== Overall Summary (Hands + Pose) ===")
    print(json.dumps(overall_summary, indent=2))

    report = {
        "dataset_root": str(dataset_root),
        "pose_model_path": str(pose_model_path),
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "config": {
            "target_classes": list(TARGET_CLASSES),
            "per_class": args.per_class,
            "hands": {
                "static_image_mode": False,
                "max_num_hands": 2,
                "min_detection_confidence": 0.5,
                "min_tracking_confidence": 0.5,
            },
            "pose": {
                "running_mode": "VIDEO",
                "num_poses": 1,
                "min_pose_detection_confidence": 0.5,
                "min_pose_presence_confidence": 0.5,
                "min_tracking_confidence": 0.5,
                "wrist_visibility_threshold": WRIST_VISIBILITY_THRESHOLD,
                "wrist_presence_threshold": WRIST_PRESENCE_THRESHOLD,
                "require_in_frame_bounds": True,
            },
            "note": "Wrist visibility indicates arm/wrist localization in Pose only and is never treated as finger landmark detection.",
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
