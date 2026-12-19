#!/usr/bin/env python3
"""Extract fixed-length RGB frame sequences for eligible local ASL clips.

Outputs one compressed NPZ per unique asset under output/<split>/ and a CSV
manifest. The source videos and annotation files are never modified.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2


SPLITS = {"train", "validation", "test"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def choose_assets(manifest: Path, labels: set[str] | None = None) -> dict[str, str]:
    """Return asset_id -> split, rejecting inconsistent or ineligible assets."""
    assignments: dict[str, set[str]] = defaultdict(set)
    for row in read_csv(manifest):
        asset = row.get("asset_id", "").strip()
        label = row.get("canonical_label", "").strip()
        split = row.get("training_split", "").strip().lower()
        eligible = row.get("training_eligible", "").strip().lower() == "true"
        if asset and eligible and split in SPLITS and (labels is None or label in labels):
            assignments[asset].add(split)
    conflicts = {asset: splits for asset, splits in assignments.items() if len(splits) != 1}
    if conflicts:
        sample = ", ".join(f"{asset}:{sorted(splits)}" for asset, splits in list(conflicts.items())[:5])
        raise ValueError(f"Assets assigned to multiple splits ({len(conflicts)}): {sample}")
    return {asset: next(iter(splits)) for asset, splits in assignments.items()}


def pose_crop(rgb: np.ndarray, landmarker) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Crop a padded square around the head, shoulders, elbows, wrists, and hips."""
    import mediapipe as mp

    height, width = rgb.shape[:2]
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        return rgb, None
    landmarks = result.pose_landmarks[0]
    # BlazePose indices: nose/ears, shoulders, elbows, wrists, and hips.
    indices = (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24)
    visible = [landmarks[i] for i in indices if getattr(landmarks[i], "visibility", 1.0) >= 0.30]
    if len(visible) < 5:
        return rgb, None
    xs = [float(np.clip(point.x, 0.0, 1.0)) * width for point in visible]
    ys = [float(np.clip(point.y, 0.0, 1.0)) * height for point in visible]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box_size = int(round(max(x_max - x_min, y_max - y_min) * 1.20))
    box_size = max(box_size, int(min(width, height) * 0.60))
    box_size = min(box_size, int(max(width, height) * 0.95))
    center_x, center_y = (x_min + x_max) / 2, (y_min + y_max) / 2
    x1 = int(round(center_x - box_size / 2))
    y1 = int(round(center_y - box_size / 2))
    x2, y2 = x1 + box_size, y1 + box_size
    pad_left, pad_top = max(0, -x1), max(0, -y1)
    pad_right, pad_bottom = max(0, x2 - width), max(0, y2 - height)
    if any((pad_left, pad_top, pad_right, pad_bottom)):
        rgb = cv2.copyMakeBorder(rgb, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT_101)
    x1 += pad_left
    x2 += pad_left
    y1 += pad_top
    y2 += pad_top
    return rgb[y1:y2, x1:x2], (x1 - pad_left, y1 - pad_top, x2 - pad_left, y2 - pad_top)


def extract(video: Path, frames: int, size: int, landmarker=None
            ) -> tuple[np.ndarray, list[int], float, list[bool], list[tuple[int, int, int, int]]]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("video cannot be opened")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if count <= 0:
            raise ValueError("video reports no frames")
        indices = np.linspace(0, count - 1, num=frames, dtype=np.int64).tolist()
        decoded: list[np.ndarray] = []
        pose_found: list[bool] = []
        boxes: list[tuple[int, int, int, int]] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise ValueError(f"could not decode frame {index}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            bbox = None
            if landmarker is not None:
                rgb, bbox = pose_crop(rgb, landmarker)
            pose_found.append(bbox is not None)
            boxes.append(bbox or (-1, -1, -1, -1))
            resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            decoded.append(resized)
        return np.stack(decoded).astype(np.uint8), indices, fps, pose_found, boxes
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="dataset_Aya_ASL root (contains videos/ and annotations/)")
    parser.add_argument("--output", type=Path, default=None,
                        help="output directory (default: <root>/preprocessed)")
    parser.add_argument("--frames", type=int, default=16, help="uniformly sampled frames per clip")
    parser.add_argument("--size", type=int, default=224, help="square RGB frame dimension")
    parser.add_argument("--pose-crop", action="store_true",
                        help="crop around MediaPipe upper-body landmarks; falls back to the full frame if absent")
    parser.add_argument("--pose-model", type=Path, default=None,
                        help="Pose Landmarker .task model (default: <root>/assets/pose_landmarker_lite.task)")
    parser.add_argument("--labels", type=str, default=None,
                        help="optional comma-separated canonical labels to preprocess (e.g. BLOOD,COUGH)")
    args = parser.parse_args()
    if args.frames < 1 or args.size < 1:
        parser.error("--frames and --size must be positive")

    root = args.root.resolve()
    output = (args.output or root / "preprocessed").resolve()
    manifest_path = root / "annotations" / "split_manifest.csv"
    assets_path = root / "annotations" / "assets.csv"
    for path in (manifest_path, assets_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    labels = {label.strip().upper() for label in args.labels.split(",") if label.strip()} if args.labels else None
    split_by_asset = choose_assets(manifest_path, labels)
    asset_rows = {row["asset_id"]: row for row in read_csv(assets_path)}
    landmarker = None
    if args.pose_crop:
        model_path = (args.pose_model or root / "assets" / "pose_landmarker_lite.task").resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Pose model not found: {model_path}")
        import mediapipe as mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
        )
        landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
    output.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, str | int | float]] = []
    for asset_id, split in sorted(split_by_asset.items()):
        asset = asset_rows.get(asset_id)
        if not asset:
            report.append({"asset_id": asset_id, "split": split, "status": "missing_asset_record"})
            continue
        relative_path = Path(asset["relative_path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            report.append({"asset_id": asset_id, "split": split, "status": "unsafe_relative_path"})
            continue
        video = root / relative_path
        if not video.is_file():
            report.append({"asset_id": asset_id, "split": split, "status": "missing_video"})
            continue
        target = output / split / f"{asset_id}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            sequence, indices, fps, pose_found, boxes = extract(video, args.frames, args.size, landmarker)
            np.savez_compressed(target, frames=sequence, frame_indices=np.asarray(indices, dtype=np.int32),
                                fps=np.float32(fps), color_space=np.asarray("RGB"),
                                pose_detected=np.asarray(pose_found, dtype=np.bool_),
                                pose_boxes=np.asarray(boxes, dtype=np.int32))
            report.append({"asset_id": asset_id, "split": split, "status": "ok",
                           "output_path": target.relative_to(output).as_posix(),
                           "frames": args.frames, "height": args.size, "width": args.size,
                           "channels": 3, "fps": fps,
                           "sampled_frame_indices": ";".join(map(str, indices)),
                           "pose_crop": args.pose_crop, "pose_detections": sum(pose_found)})
        except (OSError, ValueError, cv2.error) as exc:
            report.append({"asset_id": asset_id, "split": split, "status": "decode_error",
                           "error": str(exc)})

    report_path = output / "preprocessing_manifest.csv"
    if landmarker is not None:
        landmarker.close()
    columns = ["asset_id", "split", "status", "output_path", "frames", "height", "width",
               "channels", "fps", "sampled_frame_indices", "pose_crop", "pose_detections", "error"]
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report)
    ok_count = sum(row["status"] == "ok" for row in report)
    print(f"Processed {ok_count}/{len(report)} assets; manifest: {report_path}")
    if ok_count != len(report):
        print("Some assets were skipped or failed; inspect status/error in the manifest.")


if __name__ == "__main__":
    main()
