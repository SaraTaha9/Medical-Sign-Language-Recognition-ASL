#!/usr/bin/env python3
"""Evaluate MediaPipe Hands tracking mode on every frame of representative clips."""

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
DEFAULT_STATIC_REPORT = DEFAULT_DIAGNOSTICS_DIR / "hand_landmark_diagnostic_report.json"
DEFAULT_OUTPUT_JSON = DEFAULT_DIAGNOSTICS_DIR / "hand_tracking_diagnostic.json"


def evaluate_video_tracking(
    item: dict[str, str],
    video_path: Path | None,
    resolve_error: str | None,
) -> dict[str, Any]:
    """Decode a video sequentially and run MediaPipe Hands tracking on every frame."""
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
            "frames_with_hands": 0,
            "frames_with_two_hands": 0,
            "frames_without_hands": 0,
            "hand_detection_ratio": 0.0,
            "average_detected_hands": 0.0,
            "processing_duration_seconds": 0.0,
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {
            **base_record,
            "status": "unreadable",
            "error": "cv2.VideoCapture failed to open video",
            "width": None,
            "height": None,
            "fps": None,
            "decoded_frames": 0,
            "frames_with_hands": 0,
            "frames_with_two_hands": 0,
            "frames_without_hands": 0,
            "hand_detection_ratio": 0.0,
            "average_detected_hands": 0.0,
            "processing_duration_seconds": 0.0,
        }

    mp_hands = mp.solutions.hands
    start_time = time.perf_counter()
    decoded_frames = 0
    frames_with_hands = 0
    frames_with_two_hands = 0
    frames_without_hands = 0
    total_hands_detected = 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    read_error: str | None = None

    # Create a fresh Hands instance per video so temporal tracking resets between clips.
    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands_tracker:
            while True:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                if decoded_frames == 0:
                    height, width = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = hands_tracker.process(rgb)
                hand_count = (
                    len(result.multi_hand_landmarks)
                    if result.multi_hand_landmarks
                    else 0
                )
                decoded_frames += 1
                if hand_count == 0:
                    frames_without_hands += 1
                else:
                    frames_with_hands += 1
                    total_hands_detected += hand_count
                    if hand_count >= 2:
                        frames_with_two_hands += 1
    except (cv2.error, OSError, RuntimeError, ValueError) as exc:
        read_error = str(exc)
    finally:
        cap.release()

    duration = time.perf_counter() - start_time

    if decoded_frames == 0:
        return {
            **base_record,
            "status": "unreadable",
            "error": read_error or "0 frames decoded sequentially",
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "decoded_frames": 0,
            "frames_with_hands": 0,
            "frames_with_two_hands": 0,
            "frames_without_hands": 0,
            "hand_detection_ratio": 0.0,
            "average_detected_hands": 0.0,
            "processing_duration_seconds": round(duration, 4),
        }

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
        "frames_without_hands": frames_without_hands,
        "hand_detection_ratio": round(frames_with_hands / decoded_frames, 4),
        "average_detected_hands": round(total_hands_detected / decoded_frames, 4),
        "processing_duration_seconds": round(duration, 4),
    }


def summarize_tracking(
    records: list[dict[str, Any]], target_classes: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute overall and per-class tracking summaries."""
    per_class: dict[str, dict[str, Any]] = {}
    for label in target_classes:
        cls_rows = [r for r in records if r["canonical_label"] == label]
        readable = [r for r in cls_rows if r["decoded_frames"] > 0]
        total_frames = sum(r["decoded_frames"] for r in readable)
        with_hands = sum(r["frames_with_hands"] for r in readable)
        two_hands = sum(r["frames_with_two_hands"] for r in readable)
        without_hands = sum(r["frames_without_hands"] for r in readable)
        total_hands = sum(
            r["average_detected_hands"] * r["decoded_frames"] for r in readable
        )
        duration = sum(r["processing_duration_seconds"] for r in cls_rows)
        per_class[label] = {
            "videos_selected": len(cls_rows),
            "videos_readable": len(readable),
            "videos_unreadable": len(cls_rows) - len(readable),
            "total_decoded_frames": total_frames,
            "frames_with_hands": with_hands,
            "frames_with_two_hands": two_hands,
            "frames_without_hands": without_hands,
            "hand_detection_ratio": round(with_hands / total_frames, 4)
            if total_frames
            else 0.0,
            "average_detected_hands": round(total_hands / total_frames, 4)
            if total_frames
            else 0.0,
            "processing_duration_seconds": round(duration, 4),
        }

    readable_all = [r for r in records if r["decoded_frames"] > 0]
    total_frames_all = sum(r["decoded_frames"] for r in readable_all)
    with_hands_all = sum(r["frames_with_hands"] for r in readable_all)
    two_hands_all = sum(r["frames_with_two_hands"] for r in readable_all)
    without_hands_all = sum(r["frames_without_hands"] for r in readable_all)
    total_hands_all = sum(
        r["average_detected_hands"] * r["decoded_frames"] for r in readable_all
    )
    total_duration = sum(r["processing_duration_seconds"] for r in records)

    overall = {
        "classes_evaluated": len(target_classes),
        "videos_selected": len(records),
        "videos_readable": len(readable_all),
        "videos_unreadable": len(records) - len(readable_all),
        "total_decoded_frames": total_frames_all,
        "frames_with_hands": with_hands_all,
        "frames_with_two_hands": two_hands_all,
        "frames_without_hands": without_hands_all,
        "overall_hand_detection_ratio": round(with_hands_all / total_frames_all, 4)
        if total_frames_all
        else 0.0,
        "overall_average_detected_hands": round(total_hands_all / total_frames_all, 4)
        if total_frames_all
        else 0.0,
        "total_processing_duration_seconds": round(total_duration, 4),
        "effective_throughput_fps": round(total_frames_all / total_duration, 2)
        if total_duration > 0
        else 0.0,
    }
    return overall, per_class


def compare_with_static_report(
    static_report_path: Path,
    overall_tracking: dict[str, Any],
    per_class_tracking: dict[str, dict[str, Any]],
    tracking_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compare tracking-mode metrics against the saved static-image report."""
    if not static_report_path.is_file():
        return None

    static_data = json.loads(static_report_path.read_text(encoding="utf-8"))
    static_overall = static_data.get("overall_summary", {})
    static_per_class = static_data.get("per_class_summary", {})
    static_videos = {
        row["asset_id"]: row for row in static_data.get("videos", []) if "asset_id" in row
    }

    static_ratio = float(static_overall.get("overall_hand_detection_ratio", 0.0))
    track_ratio = float(overall_tracking["overall_hand_detection_ratio"])
    static_avg = float(static_overall.get("overall_average_detected_hands", 0.0))
    track_avg = float(overall_tracking["overall_average_detected_hands"])

    per_class_cmp: dict[str, dict[str, float]] = {}
    for label, t_stats in per_class_tracking.items():
        s_stats = static_per_class.get(label, {})
        s_r = float(s_stats.get("hand_detection_ratio", 0.0))
        t_r = float(t_stats["hand_detection_ratio"])
        s_a = float(s_stats.get("average_detected_hands", 0.0))
        t_a = float(t_stats["average_detected_hands"])
        per_class_cmp[label] = {
            "static_detection_ratio": s_r,
            "tracking_detection_ratio": t_r,
            "delta_detection_ratio": round(t_r - s_r, 4),
            "static_avg_hands": s_a,
            "tracking_avg_hands": t_a,
            "delta_avg_hands": round(t_a - s_a, 4),
        }

    per_video_cmp: list[dict[str, Any]] = []
    for t_row in tracking_records:
        aid = t_row["asset_id"]
        s_row = static_videos.get(aid, {})
        s_r = float(s_row.get("hand_detection_ratio", 0.0))
        t_r = float(t_row["hand_detection_ratio"])
        per_video_cmp.append(
            {
                "asset_id": aid,
                "canonical_label": t_row["canonical_label"],
                "static_detection_ratio": s_r,
                "tracking_detection_ratio": t_r,
                "delta_detection_ratio": round(t_r - s_r, 4),
            }
        )

    return {
        "static_report_path": str(static_report_path),
        "overall": {
            "static_sampled_frames": static_overall.get("total_sampled_frames", 0),
            "tracking_decoded_frames": overall_tracking["total_decoded_frames"],
            "static_detection_ratio": static_ratio,
            "tracking_detection_ratio": track_ratio,
            "delta_detection_ratio": round(track_ratio - static_ratio, 4),
            "static_avg_hands": static_avg,
            "tracking_avg_hands": track_avg,
            "delta_avg_hands": round(track_avg - static_avg, 4),
        },
        "per_class": per_class_cmp,
        "per_video": per_video_cmp,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--static-report", type=Path, default=DEFAULT_STATIC_REPORT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--per-class", type=int, default=2)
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

    records: list[dict[str, Any]] = []
    for item in selected:
        video_path, resolve_err = resolve_video_path(
            dataset_root, assets_by_id.get(item["asset_id"])
        )
        records.append(evaluate_video_tracking(item, video_path, resolve_err))

    overall_summary, per_class_summary = summarize_tracking(records, TARGET_CLASSES)
    comparison = compare_with_static_report(
        args.static_report, overall_summary, per_class_summary, records
    )

    print("=== Per-Video MediaPipe Hands Tracking Diagnostic ===")
    for r in records:
        if r["decoded_frames"] > 0:
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | {r['width']}x{r['height']} @ {r['fps']}fps | "
                f"frames={r['decoded_frames']:3d} | hands>=1:{r['frames_with_hands']:3d} "
                f"({r['hand_detection_ratio']:.2%}) | hands==2:{r['frames_with_two_hands']:3d} | "
                f"no_hand:{r['frames_without_hands']:3d} | avg={r['average_detected_hands']:.2f} | "
                f"time={r['processing_duration_seconds']:.2f}s"
            )
        else:
            print(
                f"{r['asset_id']} | {r['canonical_label']:8s} | UNREADABLE: {r['error']}"
            )

    print("\n=== Per-Class Summary (Tracking Mode) ===")
    for label, s in per_class_summary.items():
        cmp_note = ""
        if comparison and label in comparison["per_class"]:
            delta = comparison["per_class"][label]["delta_detection_ratio"]
            cmp_note = f" | delta_vs_static={delta:+.2%}"
        print(
            f"{label:8s} | readable={s['videos_readable']}/{s['videos_selected']} | "
            f"frames={s['total_decoded_frames']:3d} | hands>=1:{s['frames_with_hands']:3d} "
            f"({s['hand_detection_ratio']:.2%}) | two_hands:{s['frames_with_two_hands']:3d} | "
            f"avg={s['average_detected_hands']:.2f} | time={s['processing_duration_seconds']:.2f}s"
            f"{cmp_note}"
        )

    print("\n=== Overall Summary (Tracking Mode) ===")
    print(json.dumps(overall_summary, indent=2))
    if comparison:
        print("\n=== Comparison vs Static Mode ===")
        print(json.dumps(comparison["overall"], indent=2))

    report = {
        "dataset_root": str(dataset_root),
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "config": {
            "target_classes": list(TARGET_CLASSES),
            "per_class": args.per_class,
            "static_image_mode": False,
            "max_num_hands": 2,
            "min_detection_confidence": 0.5,
            "min_tracking_confidence": 0.5,
            "all_decoded_frames": True,
        },
        "overall_summary": overall_summary,
        "per_class_summary": per_class_summary,
        "comparison_vs_static": comparison,
        "videos": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
