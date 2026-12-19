#!/usr/bin/env python3
"""Pilot landmark extraction (MediaPipe Hands + Pose) for 20 representative clips."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import DATASET_ROOT, MEDIAPIPE_POSE_MODEL, OUTPUT_ROOT
from diagnose_hand_landmarks import (
    TARGET_CLASSES,
    read_csv_rows,
    resolve_video_path,
    select_representative_assets,
)

DEFAULT_DATASET_ROOT = DATASET_ROOT
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "landmark_pilot"
DEFAULT_POSE_MODEL_REL = Path("assets") / "pose_landmarker_lite.task"

NUM_HAND_SLOTS = 2
NUM_HAND_LANDMARKS = 21
NUM_POSE_LANDMARKS = 33
POSE_VISIBILITY_THRESHOLD = 0.5
POSE_PRESENCE_THRESHOLD = 0.5


def _assign_hand_slots(hand_result: Any) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Extract up to 2 hands into fixed arrays without fabricating missing coords."""
    coords = np.zeros((NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3), dtype=np.float32)
    mask = np.zeros((NUM_HAND_SLOTS,), dtype=np.bool_)
    labels = ["", ""]
    scores = np.zeros((NUM_HAND_SLOTS,), dtype=np.float32)

    if not hand_result.multi_hand_landmarks:
        return coords, mask, labels, scores

    handedness_list = hand_result.multi_handedness or []
    for idx, hand_lms in enumerate(hand_result.multi_hand_landmarks[:NUM_HAND_SLOTS]):
        label = ""
        score = 0.0
        if idx < len(handedness_list) and handedness_list[idx].classification:
            cls = handedness_list[idx].classification[0]
            label = str(cls.label)
            score = float(cls.score)

        # Prefer slot 0 for Left and slot 1 for Right when that slot is free.
        preferred = 0 if label.lower() == "left" else 1 if label.lower() == "right" else idx
        slot = preferred if not mask[preferred] else (1 - preferred if not mask[1 - preferred] else idx)

        for lm_idx, pt in enumerate(hand_lms.landmark[:NUM_HAND_LANDMARKS]):
            coords[slot, lm_idx, 0] = float(pt.x)
            coords[slot, lm_idx, 1] = float(pt.y)
            coords[slot, lm_idx, 2] = float(pt.z)
        mask[slot] = True
        labels[slot] = label
        scores[slot] = score

    return coords, mask, labels, scores


def _extract_pose_frame(pose_result: Any) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 33 Pose landmarks with explicit visibility/presence and validity mask."""
    coords = np.zeros((NUM_POSE_LANDMARKS, 3), dtype=np.float32)
    visibility = np.zeros((NUM_POSE_LANDMARKS,), dtype=np.float32)
    presence = np.zeros((NUM_POSE_LANDMARKS,), dtype=np.float32)
    mask = np.zeros((NUM_POSE_LANDMARKS,), dtype=np.bool_)

    if not pose_result.pose_landmarks:
        return False, coords, visibility, presence, mask

    pose_lms = pose_result.pose_landmarks[0]
    for lm_idx, pt in enumerate(pose_lms[:NUM_POSE_LANDMARKS]):
        x = float(pt.x)
        y = float(pt.y)
        z = float(pt.z)
        vis = float(getattr(pt, "visibility", 0.0) or 0.0)
        pres = float(getattr(pt, "presence", 0.0) or 0.0)

        coords[lm_idx, 0] = x
        coords[lm_idx, 1] = y
        coords[lm_idx, 2] = z
        visibility[lm_idx] = vis
        presence[lm_idx] = pres
        mask[lm_idx] = (
            vis >= POSE_VISIBILITY_THRESHOLD
            and pres >= POSE_PRESENCE_THRESHOLD
            and 0.0 <= x <= 1.0
            and 0.0 <= y <= 1.0
        )

    return True, coords, visibility, presence, mask


def extract_single_video(
    item: dict[str, str],
    video_path: Path | None,
    resolve_error: str | None,
    pose_model_bytes: bytes,
    output_dir: Path,
) -> dict[str, Any]:
    """Sequentially extract raw Hands + Pose landmarks for one video and save NPZ."""
    asset_id = item["asset_id"]
    label = item["canonical_label"]
    split = item["training_split"]

    if resolve_error or video_path is None:
        return {
            "asset_id": asset_id,
            "canonical_label": label,
            "training_split": split,
            "status": "error",
            "error": resolve_error or "unresolved video path",
            "npz_path": None,
            "frames": 0,
            "extraction_duration_seconds": 0.0,
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {
            "asset_id": asset_id,
            "canonical_label": label,
            "training_split": split,
            "status": "error",
            "error": "cv2.VideoCapture failed to open video",
            "npz_path": None,
            "frames": 0,
            "extraction_duration_seconds": 0.0,
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    effective_fps = fps if fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mp_hands = mp.solutions.hands
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=pose_model_bytes),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_indices: list[int] = []
    timestamps_ms: list[int] = []
    hand_coords_list: list[np.ndarray] = []
    hand_mask_list: list[np.ndarray] = []
    hand_labels_list: list[list[str]] = []
    hand_scores_list: list[np.ndarray] = []
    pose_detected_list: list[bool] = []
    pose_coords_list: list[np.ndarray] = []
    pose_vis_list: list[np.ndarray] = []
    pose_pres_list: list[np.ndarray] = []
    pose_mask_list: list[np.ndarray] = []

    last_timestamp_ms = -1
    read_error: str | None = None
    start_time = time.perf_counter()
    hands_tracker = None
    pose_landmarker = None

    try:
        hands_tracker = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=NUM_HAND_SLOTS,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        pose_landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(pose_options)

        frame_idx = 0
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break
            if frame_idx == 0:
                height, width = bgr.shape[:2]

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_res = hands_tracker.process(rgb)
            h_coords, h_mask, h_labels, h_scores = _assign_hand_slots(hand_res)

            ts_ms = int(round(frame_idx * (1000.0 / effective_fps)))
            if ts_ms <= last_timestamp_ms:
                ts_ms = last_timestamp_ms + 1
            last_timestamp_ms = ts_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_res = pose_landmarker.detect_for_video(mp_image, ts_ms)
            p_ok, p_coords, p_vis, p_pres, p_mask = _extract_pose_frame(pose_res)

            frame_indices.append(frame_idx)
            timestamps_ms.append(ts_ms)
            hand_coords_list.append(h_coords)
            hand_mask_list.append(h_mask)
            hand_labels_list.append(h_labels)
            hand_scores_list.append(h_scores)
            pose_detected_list.append(p_ok)
            pose_coords_list.append(p_coords)
            pose_vis_list.append(p_vis)
            pose_pres_list.append(p_pres)
            pose_mask_list.append(p_mask)

            frame_idx += 1
    except (cv2.error, OSError, RuntimeError, ValueError) as exc:
        read_error = str(exc)
    finally:
        if hands_tracker is not None:
            hands_tracker.close()
        if pose_landmarker is not None:
            pose_landmarker.close()
        cap.release()

    num_frames = len(frame_indices)
    if num_frames == 0:
        duration = time.perf_counter() - start_time
        return {
            "asset_id": asset_id,
            "canonical_label": label,
            "training_split": split,
            "status": "error",
            "error": read_error or "0 frames decoded sequentially",
            "npz_path": None,
            "frames": 0,
            "extraction_duration_seconds": round(duration, 4),
        }

    hand_landmarks_arr = np.stack(hand_coords_list).astype(np.float32)
    hand_mask_arr = np.stack(hand_mask_list).astype(np.bool_)
    frame_has_hand_arr = hand_mask_arr.any(axis=1).astype(np.bool_)
    hand_handedness_arr = np.asarray(hand_labels_list, dtype="<U5")
    hand_scores_arr = np.stack(hand_scores_list).astype(np.float32)
    pose_detected_arr = np.asarray(pose_detected_list, dtype=np.bool_)
    pose_landmarks_arr = np.stack(pose_coords_list).astype(np.float32)
    pose_visibility_arr = np.stack(pose_vis_list).astype(np.float32)
    pose_presence_arr = np.stack(pose_pres_list).astype(np.float32)
    pose_mask_arr = np.stack(pose_mask_list).astype(np.bool_)

    npz_path = output_dir / f"{asset_id}.npz"
    np.savez_compressed(
        npz_path,
        asset_id=np.asarray(asset_id),
        canonical_label=np.asarray(label),
        training_split=np.asarray(split),
        fps=np.float32(fps),
        frame_width=np.int32(width),
        frame_height=np.int32(height),
        frame_indices=np.asarray(frame_indices, dtype=np.int32),
        timestamps_ms=np.asarray(timestamps_ms, dtype=np.int64),
        hand_landmarks=hand_landmarks_arr,
        hand_mask=hand_mask_arr,
        frame_has_hand=frame_has_hand_arr,
        hand_handedness=hand_handedness_arr,
        hand_handedness_score=hand_scores_arr,
        pose_detected=pose_detected_arr,
        pose_landmarks=pose_landmarks_arr,
        pose_visibility=pose_visibility_arr,
        pose_presence=pose_presence_arr,
        pose_landmark_mask=pose_mask_arr,
    )
    duration = time.perf_counter() - start_time

    frames_with_hands = int(frame_has_hand_arr.sum())
    frames_with_two_hands = int((hand_mask_arr.sum(axis=1) >= 2).sum())
    frames_with_pose = int(pose_detected_arr.sum())
    total_hand_slots = int(hand_mask_arr.size)
    detected_hand_slots = int(hand_mask_arr.sum())
    total_pose_slots = int(pose_mask_arr.size)
    visible_pose_slots = int(pose_mask_arr.sum())

    return {
        "asset_id": asset_id,
        "canonical_label": label,
        "training_split": split,
        "status": "ok" if read_error is None else "partial_error",
        "error": read_error,
        "npz_path": str(npz_path),
        "npz_size_bytes": npz_path.stat().st_size,
        "frames": num_frames,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "hand_detection_ratio": round(frames_with_hands / num_frames, 4),
        "two_hands_detection_ratio": round(frames_with_two_hands / num_frames, 4),
        "pose_detection_ratio": round(frames_with_pose / num_frames, 4),
        "missing_hand_frame_ratio": round(1.0 - (frames_with_hands / num_frames), 4),
        "missing_hand_slot_ratio": round(1.0 - (detected_hand_slots / total_hand_slots), 4),
        "missing_pose_landmark_ratio": round(1.0 - (visible_pose_slots / total_pose_slots), 4),
        "extraction_duration_seconds": round(duration, 4),
    }


def validate_npz_file(npz_path: Path, expected_frames: int) -> dict[str, Any]:
    """Reopen an extracted NPZ and verify shapes, finiteness, and coordinate ranges."""
    issues: list[str] = []
    with np.load(npz_path, allow_pickle=False) as archive:
        expected_shapes = {
            "frame_indices": (expected_frames,),
            "timestamps_ms": (expected_frames,),
            "hand_landmarks": (expected_frames, NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3),
            "hand_mask": (expected_frames, NUM_HAND_SLOTS),
            "frame_has_hand": (expected_frames,),
            "hand_handedness": (expected_frames, NUM_HAND_SLOTS),
            "hand_handedness_score": (expected_frames, NUM_HAND_SLOTS),
            "pose_detected": (expected_frames,),
            "pose_landmarks": (expected_frames, NUM_POSE_LANDMARKS, 3),
            "pose_visibility": (expected_frames, NUM_POSE_LANDMARKS),
            "pose_presence": (expected_frames, NUM_POSE_LANDMARKS),
            "pose_landmark_mask": (expected_frames, NUM_POSE_LANDMARKS),
        }
        for key, shape in expected_shapes.items():
            if key not in archive.files:
                issues.append(f"missing key: {key}")
            elif archive[key].shape != shape:
                issues.append(f"{key} shape {archive[key].shape} != {shape}")

        numeric_keys = (
            "timestamps_ms",
            "hand_landmarks",
            "hand_handedness_score",
            "pose_landmarks",
            "pose_visibility",
            "pose_presence",
        )
        for key in numeric_keys:
            if key in archive.files and not np.isfinite(archive[key]).all():
                issues.append(f"non-finite values (NaN/Inf) in {key}")

        hand_lms = archive["hand_landmarks"]
        hand_mask = archive["hand_mask"]
        pose_lms = archive["pose_landmarks"]
        pose_mask = archive["pose_landmark_mask"]

        detected_hands = hand_lms[hand_mask]
        hand_ranges = {}
        if detected_hands.size > 0:
            hand_ranges = {
                "x": [round(float(detected_hands[:, :, 0].min()), 4), round(float(detected_hands[:, :, 0].max()), 4)],
                "y": [round(float(detected_hands[:, :, 1].min()), 4), round(float(detected_hands[:, :, 1].max()), 4)],
                "z": [round(float(detected_hands[:, :, 2].min()), 4), round(float(detected_hands[:, :, 2].max()), 4)],
            }
            if float(np.abs(detected_hands).max()) > 5.0:
                issues.append(f"extreme hand coordinate magnitude: {float(np.abs(detected_hands).max())}")

        # Verify undetected hand slots were not filled with non-zero placeholder coordinates.
        undetected_hands = hand_lms[~hand_mask]
        if undetected_hands.size > 0 and float(np.abs(undetected_hands).max()) != 0.0:
            issues.append("non-zero coordinates found in masked-out hand slots")

        visible_pose = pose_lms[pose_mask]
        pose_ranges = {}
        if visible_pose.size > 0:
            pose_ranges = {
                "x": [round(float(visible_pose[:, 0].min()), 4), round(float(visible_pose[:, 0].max()), 4)],
                "y": [round(float(visible_pose[:, 1].min()), 4), round(float(visible_pose[:, 1].max()), 4)],
                "z": [round(float(visible_pose[:, 2].min()), 4), round(float(visible_pose[:, 2].max()), 4)],
            }
            if (
                pose_ranges["x"][0] < 0.0
                or pose_ranges["x"][1] > 1.0
                or pose_ranges["y"][0] < 0.0
                or pose_ranges["y"][1] > 1.0
            ):
                issues.append(f"visible pose x/y outside [0,1]: {pose_ranges}")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "hand_coord_ranges": hand_ranges,
        "pose_visible_coord_ranges": pose_ranges,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pose-model", type=Path, default=None)
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_model_path = (
        args.pose_model
        or (
            MEDIAPIPE_POSE_MODEL
            if args.dataset_root == DEFAULT_DATASET_ROOT
            else dataset_root / DEFAULT_POSE_MODEL_REL
        )
    ).resolve()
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
    errors: list[dict[str, Any]] = []
    total_start = time.perf_counter()

    for item in selected:
        video_path, resolve_err = resolve_video_path(
            dataset_root, assets_by_id.get(item["asset_id"])
        )
        rec = extract_single_video(
            item, video_path, resolve_err, pose_model_bytes, output_dir
        )
        if rec["npz_path"] is not None:
            validation = validate_npz_file(Path(rec["npz_path"]), rec["frames"])
            rec["validation"] = validation
            if not validation["valid"]:
                errors.append({"asset_id": rec["asset_id"], "issues": validation["issues"]})
        else:
            rec["validation"] = {"valid": False, "issues": [rec.get("error", "extraction failed")]}
            errors.append({"asset_id": rec["asset_id"], "error": rec.get("error")})
        records.append(rec)

    total_duration = time.perf_counter() - total_start
    ok_records = [r for r in records if r["status"] == "ok"]
    total_frames = sum(r["frames"] for r in ok_records)
    total_npz_bytes = sum(r.get("npz_size_bytes", 0) for r in ok_records)

    summary = {
        "processed_videos": len(records),
        "successful_videos": len(ok_records),
        "failed_videos": len(records) - len(ok_records),
        "validated_npz_count": sum(1 for r in records if r["validation"]["valid"]),
        "total_frames": total_frames,
        "total_npz_size_bytes": total_npz_bytes,
        "mean_hand_detection_ratio": round(
            sum(r["hand_detection_ratio"] * r["frames"] for r in ok_records) / total_frames, 4
        )
        if total_frames
        else 0.0,
        "mean_pose_detection_ratio": round(
            sum(r["pose_detection_ratio"] * r["frames"] for r in ok_records) / total_frames, 4
        )
        if total_frames
        else 0.0,
        "mean_missing_hand_frame_ratio": round(
            sum(r["missing_hand_frame_ratio"] * r["frames"] for r in ok_records) / total_frames, 4
        )
        if total_frames
        else 0.0,
        "mean_missing_hand_slot_ratio": round(
            sum(r["missing_hand_slot_ratio"] * r["frames"] for r in ok_records) / total_frames, 4
        )
        if total_frames
        else 0.0,
        "mean_missing_pose_landmark_ratio": round(
            sum(r["missing_pose_landmark_ratio"] * r["frames"] for r in ok_records) / total_frames, 4
        )
        if total_frames
        else 0.0,
        "total_extraction_duration_seconds": round(total_duration, 4),
        "error_count": len(errors),
    }

    metadata = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "pose_model_path": str(pose_model_path),
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "normalized": False,
        "temporally_resampled": False,
        "schema": {
            "hand_landmarks": "(T, 2, 21, 3) float32 - raw x,y,z; slot 0=Left preferred, slot 1=Right preferred; 0.0 when masked",
            "hand_mask": "(T, 2) bool - True when hand slot detected",
            "frame_has_hand": "(T,) bool",
            "hand_handedness": "(T, 2) <U5 - 'Left', 'Right', or ''",
            "hand_handedness_score": "(T, 2) float32",
            "pose_detected": "(T,) bool",
            "pose_landmarks": "(T, 33, 3) float32 - raw x,y,z; 0.0 when pose not detected",
            "pose_visibility": "(T, 33) float32",
            "pose_presence": "(T, 33) float32",
            "pose_landmark_mask": "(T, 33) bool - visibility>=0.5, presence>=0.5, in [0,1]",
            "timestamps_ms": "(T,) int64",
            "frame_indices": "(T,) int32",
        },
        "summary": summary,
        "errors": errors,
        "videos": records,
    }

    metadata_path = output_dir / "pilot_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== Pilot Landmark Extraction & Validation Summary ===")
    for r in records:
        v_ok = r["validation"]["valid"]
        print(
            f"{r['asset_id']} | {r['canonical_label']:8s} | frames={r['frames']:3d} | "
            f"hand_det={r['hand_detection_ratio']:6.2%} | pose_det={r['pose_detection_ratio']:6.2%} | "
            f"miss_hand_slot={r['missing_hand_slot_ratio']:6.2%} | "
            f"miss_pose_lm={r['missing_pose_landmark_ratio']:6.2%} | "
            f"npz={r.get('npz_size_bytes', 0)/1024:6.1f}KB | valid={v_ok}"
        )
    print("\nOverall Summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved metadata JSON to: {metadata_path}")
    return 0 if len(errors) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
