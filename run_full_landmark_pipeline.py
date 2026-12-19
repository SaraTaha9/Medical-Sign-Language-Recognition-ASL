#!/usr/bin/env python3
"""Unified, resumable, sequential full-dataset landmark pipeline.

Executes extraction -> normalization -> stabilization one video at a time for all
training-eligible videos in ``dataset_Aya_ASL``, reusing the validated pilot
logic and exact output schemas without modifying any pilot or source files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import DATASET_ROOT, MEDIAPIPE_POSE_MODEL, OUTPUT_ROOT
from audit_normalization_pilot import INVARIANT_TOL, audit_video
from diagnose_hand_landmarks import (
    read_csv_rows,
    resolve_video_path,
)
from extract_landmarks_pilot import (
    DEFAULT_POSE_MODEL_REL,
    NUM_HAND_LANDMARKS,
    NUM_HAND_SLOTS,
    NUM_POSE_LANDMARKS,
    extract_single_video,
    validate_npz_file,
)
from normalize_landmarks_pilot import (
    NUM_UPPER_POSE,
    normalize_single_npz,
    validate_normalized_npz,
)
from stabilize_hand_tracks_pilot import (
    AMBIGUITY_MARGIN,
    HANDEDNESS_SOFT_PENALTY,
    MAX_DISPLACEMENT,
    MAX_GAP_FRAMES,
    stabilize_video,
)

DEFAULT_DATASET_ROOT = DATASET_ROOT
DEFAULT_OUTPUT_ROOT = OUTPUT_ROOT / "landmarks_full"
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}

MANIFEST_COLUMNS = [
    "asset_id",
    "sample_id",
    "training_split",
    "canonical_label",
    "source_dataset",
    "video_path",
    "status",
    "frames",
    "fps",
    "width",
    "height",
    "raw_npz_path",
    "normalized_npz_path",
    "stabilized_npz_path",
    "raw_valid",
    "normalized_valid",
    "normalization_invariants_ok",
    "stabilized_valid",
    "hand_detection_ratio",
    "pose_detection_ratio",
    "ambiguous_frames",
    "unassigned_detections",
    "corrected_events",
    "track_fragmentation_breaks",
    "duration_seconds",
    "error",
    "processed_at_utc",
]


def select_eligible_assets(manifest_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Select all training-eligible rows, validating split and asset uniqueness."""
    selected: list[dict[str, str]] = []
    seen_assets: dict[str, tuple[str, str]] = {}

    for row in manifest_rows:
        if row.get("training_eligible", "").strip().lower() != "true":
            continue
        asset_id = row.get("asset_id", "").strip()
        label = row.get("canonical_label", "").strip()
        split = row.get("training_split", "").strip().lower()
        if not asset_id or not label or split not in SPLIT_ORDER:
            raise ValueError(
                f"Invalid eligible row in split_manifest.csv: asset={asset_id!r}, "
                f"label={label!r}, split={split!r}"
            )
        if asset_id in seen_assets:
            raise ValueError(
                f"Duplicate training-eligible asset_id {asset_id!r} in split_manifest.csv"
            )
        seen_assets[asset_id] = (split, label)
        selected.append(
            {
                "asset_id": asset_id,
                "sample_id": row.get("sample_id", "").strip(),
                "canonical_label": label,
                "training_split": split,
                "source_dataset": row.get("source_dataset", "").strip(),
            }
        )

    selected.sort(
        key=lambda r: (SPLIT_ORDER[r["training_split"]], r["canonical_label"], r["asset_id"])
    )
    return selected


def check_normalization_invariants(norm_path: Path, raw_path: Path) -> tuple[bool, list[str]]:
    """Run the mathematical normalization audit checks for a single video."""
    res = audit_video(norm_path, raw_path)
    issues: list[str] = []

    if not res["frame_idx_match_raw"]:
        issues.append("normalized frame_indices do not match raw")

    hl = res["hand_local"]
    if hl["wrist_max_abs_err"] > INVARIANT_TOL:
        issues.append(f"hand wrist error {hl['wrist_max_abs_err']} > {INVARIANT_TOL}")
    if hl["palm_len_max_err_from_1"] > INVARIANT_TOL:
        issues.append(f"hand palm scale error {hl['palm_len_max_err_from_1']} > {INVARIANT_TOL}")
    if hl["invalid_nonzero_max"] > 0.0:
        issues.append(f"non-zero invalid hand_local entries: {hl['invalid_nonzero_max']}")

    sn = res["shoulder_norm"]
    if not sn["mask_exact_match"]:
        issues.append("shoulder mask mismatch vs raw pose")
    if sn["shoulder_center_max_abs_err"] > INVARIANT_TOL:
        issues.append(f"shoulder center error {sn['shoulder_center_max_abs_err']} > {INVARIANT_TOL}")
    if sn["shoulder_width_max_err_from_1"] > INVARIANT_TOL:
        issues.append(f"shoulder width error {sn['shoulder_width_max_err_from_1']} > {INVARIANT_TOL}")
    if sn["invalid_pose_xy_nonzero_max"] > 0.0:
        issues.append(f"non-zero invalid pose_xy entries: {sn['invalid_pose_xy_nonzero_max']}")

    hg = res["hand_global"]
    if not hg["mask_exact_match"]:
        issues.append("hand_global mask mismatch vs raw masks")
    if hg["recomp_max_abs_err"] > INVARIANT_TOL:
        issues.append(f"hand_global error {hg['recomp_max_abs_err']} > {INVARIANT_TOL}")
    if hg["invalid_nonzero_max"] > 0.0:
        issues.append(f"non-zero invalid hand_global entries: {hg['invalid_nonzero_max']}")

    pd_res = res["pose_depth"]
    if pd_res["recomp_max_abs_err"] > INVARIANT_TOL:
        issues.append(f"pose_z error {pd_res['recomp_max_abs_err']} > {INVARIANT_TOL}")
    if pd_res["shoulder_z_mid_max_abs_err"] > INVARIANT_TOL:
        issues.append(f"pose_z shoulder mid error {pd_res['shoulder_z_mid_max_abs_err']} > {INVARIANT_TOL}")
    if pd_res["invalid_pose_z_nonzero_max"] > 0.0:
        issues.append(f"non-zero invalid pose_z entries: {pd_res['invalid_pose_z_nonzero_max']}")

    return len(issues) == 0, issues


def validate_stabilized_npz(npz_path: Path, expected_frames: int) -> dict[str, Any]:
    """Validate shapes, dtypes, finiteness, masks, and non-fabrication on stabilized NPZ."""
    issues: list[str] = []
    if expected_frames <= 0:
        return {"valid": False, "issues": [f"invalid expected_frames={expected_frames}"]}

    expected: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {
        "frame_indices": ((expected_frames,), np.dtype("int32")),
        "timestamps_ms": ((expected_frames,), np.dtype("int64")),
        "orig_hand_mask": ((expected_frames, NUM_HAND_SLOTS), np.dtype("bool")),
        "orig_hand_handedness": ((expected_frames, NUM_HAND_SLOTS), np.dtype("<U5")),
        "orig_hand_handedness_score": ((expected_frames, NUM_HAND_SLOTS), np.dtype("float32")),
        "orig_hand_landmarks_raw": (
            (expected_frames, NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3),
            np.dtype("float32"),
        ),
        "orig_normalized_hand_local": (
            (expected_frames, NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3),
            np.dtype("float32"),
        ),
        "orig_normalized_hand_global": ((expected_frames, NUM_HAND_SLOTS, 2), np.dtype("float32")),
        "normalized_pose_xy": ((expected_frames, NUM_UPPER_POSE, 2), np.dtype("float32")),
        "normalized_pose_z": ((expected_frames, NUM_UPPER_POSE), np.dtype("float32")),
        "pose_landmark_mask": ((expected_frames, NUM_UPPER_POSE), np.dtype("bool")),
        "stabilized_hand_landmarks_raw": (
            (expected_frames, NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3),
            np.dtype("float32"),
        ),
        "stabilized_hand_local": (
            (expected_frames, NUM_HAND_SLOTS, NUM_HAND_LANDMARKS, 3),
            np.dtype("float32"),
        ),
        "stabilized_hand_global": ((expected_frames, NUM_HAND_SLOTS, 2), np.dtype("float32")),
        "stabilized_hand_scale": ((expected_frames, NUM_HAND_SLOTS), np.dtype("float32")),
        "stabilized_hand_handedness": ((expected_frames, NUM_HAND_SLOTS), np.dtype("<U5")),
        "stabilized_hand_handedness_score": ((expected_frames, NUM_HAND_SLOTS), np.dtype("float32")),
        "stabilized_track_mask": ((expected_frames, NUM_HAND_SLOTS), np.dtype("bool")),
        "stabilized_source_slot": ((expected_frames, NUM_HAND_SLOTS), np.dtype("int8")),
        "stabilized_ambiguous_mask": ((expected_frames,), np.dtype("bool")),
        "stabilized_unassigned_mask": ((expected_frames, NUM_HAND_SLOTS), np.dtype("bool")),
        "gap_from_prev_valid_frame": ((expected_frames, NUM_HAND_SLOTS), np.dtype("int32")),
        "tracking_validity_masks": ((expected_frames, 5), np.dtype("bool")),
    }
    required_scalars = ("asset_id", "canonical_label", "training_split")

    try:
        with np.load(npz_path, allow_pickle=False) as arc:
            for key in arc.files:
                if arc[key].dtype == np.dtype("O"):
                    issues.append(f"object array found in key '{key}'")

            for key in required_scalars:
                if key not in arc.files:
                    issues.append(f"missing scalar '{key}'")

            for key, (exp_shape, exp_dtype) in expected.items():
                if key not in arc.files:
                    issues.append(f"missing key '{key}'")
                    continue
                arr = arc[key]
                if tuple(arr.shape) != exp_shape:
                    issues.append(f"{key} shape {arr.shape} != {exp_shape}")
                if arr.dtype != exp_dtype:
                    issues.append(f"{key} dtype {arr.dtype} != {exp_dtype}")
                if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
                    if not np.isfinite(arr).all():
                        issues.append(f"non-finite values in '{key}'")

            if not issues:
                ts = arc["timestamps_ms"]
                if ts.shape[0] > 1 and not (np.diff(ts) > 0).all():
                    issues.append("timestamps_ms is not strictly increasing")

                stab_mask = arc["stabilized_track_mask"]
                src_slot = arc["stabilized_source_slot"]
                ambig = arc["stabilized_ambiguous_mask"]
                unassign = arc["stabilized_unassigned_mask"]
                tvm = arc["tracking_validity_masks"]

                if (~stab_mask).any():
                    for key in (
                        "stabilized_hand_landmarks_raw",
                        "stabilized_hand_local",
                        "stabilized_hand_global",
                        "stabilized_hand_scale",
                        "stabilized_hand_handedness_score",
                    ):
                        if float(np.abs(arc[key][~stab_mask]).max()) != 0.0:
                            issues.append(f"non-zero {key} in masked-out track slots")
                    if not (src_slot[~stab_mask] == -1).all():
                        issues.append("stabilized_source_slot != -1 in masked-out track slots")

                if stab_mask.any() and not np.isin(src_slot[stab_mask], [0, 1]).all():
                    issues.append("invalid stabilized_source_slot values in active track slots")

                expected_tvm = np.stack(
                    [
                        stab_mask[:, 0],
                        stab_mask[:, 1],
                        ambig,
                        unassign[:, 0],
                        unassign[:, 1],
                    ],
                    axis=1,
                )
                if not np.array_equal(tvm, expected_tvm):
                    issues.append("tracking_validity_masks inconsistent with component masks")
    except (OSError, ValueError, KeyError, EOFError) as exc:
        issues.append(f"failed to load stabilized NPZ: {exc}")

    return {"valid": len(issues) == 0, "issues": issues}


def validate_existing_triplet(
    raw_path: Path, norm_path: Path, stab_path: Path
) -> dict[str, Any]:
    """Verify an existing (raw, normalized, stabilized) triplet passes full validation."""
    if not (raw_path.is_file() and norm_path.is_file() and stab_path.is_file()):
        return {"valid": False, "reason": "missing one or more output NPZs"}

    try:
        with np.load(raw_path, allow_pickle=False) as raw_arc:
            if "frame_indices" not in raw_arc.files or "timestamps_ms" not in raw_arc.files:
                return {"valid": False, "reason": "raw NPZ missing frame_indices/timestamps_ms"}
            t_frames = int(raw_arc["frame_indices"].shape[0])
            if t_frames <= 0:
                return {"valid": False, "reason": "raw NPZ has 0 frames"}
            raw_fi = raw_arc["frame_indices"].copy()
            raw_ts = raw_arc["timestamps_ms"].copy()
            fps = float(raw_arc["fps"].item()) if "fps" in raw_arc.files else 0.0
            width = int(raw_arc["frame_width"].item()) if "frame_width" in raw_arc.files else 0
            height = int(raw_arc["frame_height"].item()) if "frame_height" in raw_arc.files else 0
            hand_det_ratio = float(raw_arc["frame_has_hand"].mean()) if "frame_has_hand" in raw_arc.files else 0.0
            pose_det_ratio = float(raw_arc["pose_detected"].mean()) if "pose_detected" in raw_arc.files else 0.0
    except (OSError, ValueError, KeyError, EOFError) as exc:
        return {"valid": False, "reason": f"corrupt raw NPZ: {exc}"}

    raw_chk = validate_npz_file(raw_path, t_frames)
    if not raw_chk["valid"]:
        return {"valid": False, "reason": f"raw validation failed: {raw_chk['issues']}"}

    norm_chk = validate_normalized_npz(norm_path, t_frames)
    if not norm_chk["valid"]:
        return {"valid": False, "reason": f"normalized validation failed: {norm_chk['issues']}"}

    inv_ok, inv_issues = check_normalization_invariants(norm_path, raw_path)
    if not inv_ok:
        return {"valid": False, "reason": f"normalization invariants failed: {inv_issues}"}

    stab_chk = validate_stabilized_npz(stab_path, t_frames)
    if not stab_chk["valid"]:
        return {"valid": False, "reason": f"stabilized validation failed: {stab_chk['issues']}"}

    try:
        with np.load(stab_path, allow_pickle=False) as stab_arc:
            if not np.array_equal(raw_fi, stab_arc["frame_indices"]):
                return {"valid": False, "reason": "stabilized frame_indices mismatch raw"}
            if not np.array_equal(raw_ts, stab_arc["timestamps_ms"]):
                return {"valid": False, "reason": "stabilized timestamps_ms mismatch raw"}
            ambiguous_frames = int(stab_arc["stabilized_ambiguous_mask"].sum())
            unassigned_detections = int(stab_arc["stabilized_unassigned_mask"].sum())
    except (OSError, ValueError, KeyError, EOFError) as exc:
        return {"valid": False, "reason": f"failed reading stabilized metrics: {exc}"}

    return {
        "valid": True,
        "frames": t_frames,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "hand_detection_ratio": round(hand_det_ratio, 4),
        "pose_detection_ratio": round(pose_det_ratio, 4),
        "ambiguous_frames": ambiguous_frames,
        "unassigned_detections": unassigned_detections,
    }


def _safe_unlink(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _write_manifest_atomic(manifest_path: Path, rows: list[dict[str, Any]]) -> None:
    tmp_path = manifest_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})
    os.replace(tmp_path, manifest_path)


def _write_json_atomic(json_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = json_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, json_path)


def process_single_asset(
    item: dict[str, str],
    video_path: Path | None,
    resolve_error: str | None,
    pose_model_bytes: bytes,
    output_root: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Run or safely resume extract -> normalize -> stabilize for a single video."""
    asset_id = item["asset_id"]
    split = item["training_split"]
    label = item["canonical_label"]
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_dir = output_root / "raw" / split
    norm_dir = output_root / "normalized" / split
    stab_dir = output_root / "stabilized" / split
    raw_path = raw_dir / f"{asset_id}.npz"
    norm_path = norm_dir / f"{asset_id}.npz"
    stab_path = stab_dir / f"{asset_id}.npz"

    base_row: dict[str, Any] = {
        "asset_id": asset_id,
        "sample_id": item.get("sample_id", ""),
        "training_split": split,
        "canonical_label": label,
        "source_dataset": item.get("source_dataset", ""),
        "video_path": str(video_path) if video_path else "",
        "status": "error",
        "frames": 0,
        "fps": "",
        "width": "",
        "height": "",
        "raw_npz_path": "",
        "normalized_npz_path": "",
        "stabilized_npz_path": "",
        "raw_valid": False,
        "normalized_valid": False,
        "normalization_invariants_ok": False,
        "stabilized_valid": False,
        "hand_detection_ratio": "",
        "pose_detection_ratio": "",
        "ambiguous_frames": "",
        "unassigned_detections": "",
        "corrected_events": "",
        "track_fragmentation_breaks": "",
        "duration_seconds": 0.0,
        "error": "",
        "processed_at_utc": now_utc,
    }

    if not force:
        existing = validate_existing_triplet(raw_path, norm_path, stab_path)
        if existing["valid"]:
            return {
                **base_row,
                "status": "skipped_validated",
                "frames": existing["frames"],
                "fps": existing["fps"],
                "width": existing["width"],
                "height": existing["height"],
                "raw_npz_path": str(raw_path),
                "normalized_npz_path": str(norm_path),
                "stabilized_npz_path": str(stab_path),
                "raw_valid": True,
                "normalized_valid": True,
                "normalization_invariants_ok": True,
                "stabilized_valid": True,
                "hand_detection_ratio": existing["hand_detection_ratio"],
                "pose_detection_ratio": existing["pose_detection_ratio"],
                "ambiguous_frames": existing["ambiguous_frames"],
                "unassigned_detections": existing["unassigned_detections"],
            }

    if resolve_error or video_path is None:
        return {**base_row, "error": resolve_error or "unresolved video path"}

    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)
    stab_dir.mkdir(parents=True, exist_ok=True)

    # Clear any stale/invalid outputs before reprocessing this asset.
    _safe_unlink(raw_path)
    _safe_unlink(norm_path)
    _safe_unlink(stab_path)

    start_time = time.perf_counter()
    try:
        raw_rec = extract_single_video(
            item, video_path, resolve_error, pose_model_bytes, raw_dir
        )
        if raw_rec["status"] != "ok" or not raw_rec.get("npz_path"):
            _safe_unlink(raw_path)
            err = raw_rec.get("error") or f"extraction status={raw_rec['status']}"
            return {
                **base_row,
                "frames": int(raw_rec.get("frames", 0)),
                "duration_seconds": round(time.perf_counter() - start_time, 4),
                "error": err,
            }

        frames = int(raw_rec["frames"])
        raw_chk = validate_npz_file(raw_path, frames)
        if not raw_chk["valid"]:
            _safe_unlink(raw_path)
            return {
                **base_row,
                "frames": frames,
                "duration_seconds": round(time.perf_counter() - start_time, 4),
                "error": f"raw NPZ validation failed: {raw_chk['issues']}",
            }

        norm_rec, _ = normalize_single_npz(raw_path, norm_dir)
        norm_ok = bool(norm_rec.get("validation", {}).get("valid", False))
        if not norm_ok:
            _safe_unlink(norm_path)
            return {
                **base_row,
                "frames": frames,
                "raw_npz_path": str(raw_path),
                "raw_valid": True,
                "duration_seconds": round(time.perf_counter() - start_time, 4),
                "error": f"normalized NPZ validation failed: {norm_rec.get('validation', {}).get('issues')}",
            }

        inv_ok, inv_issues = check_normalization_invariants(norm_path, raw_path)
        if not inv_ok:
            _safe_unlink(norm_path)
            return {
                **base_row,
                "frames": frames,
                "raw_npz_path": str(raw_path),
                "raw_valid": True,
                "duration_seconds": round(time.perf_counter() - start_time, 4),
                "error": f"normalization invariants failed: {inv_issues}",
            }

        stab_summary, _ = stabilize_video(norm_path, raw_path, stab_dir)
        stab_chk = validate_stabilized_npz(stab_path, frames)
        if not stab_chk["valid"]:
            _safe_unlink(stab_path)
            return {
                **base_row,
                "frames": frames,
                "raw_npz_path": str(raw_path),
                "normalized_npz_path": str(norm_path),
                "raw_valid": True,
                "normalized_valid": True,
                "normalization_invariants_ok": True,
                "duration_seconds": round(time.perf_counter() - start_time, 4),
                "error": f"stabilized NPZ validation failed: {stab_chk['issues']}",
            }

        elapsed = round(time.perf_counter() - start_time, 4)
        return {
            **base_row,
            "status": "ok",
            "frames": frames,
            "fps": raw_rec.get("fps", ""),
            "width": raw_rec.get("width", ""),
            "height": raw_rec.get("height", ""),
            "raw_npz_path": str(raw_path),
            "normalized_npz_path": str(norm_path),
            "stabilized_npz_path": str(stab_path),
            "raw_valid": True,
            "normalized_valid": True,
            "normalization_invariants_ok": True,
            "stabilized_valid": True,
            "hand_detection_ratio": raw_rec.get("hand_detection_ratio", ""),
            "pose_detection_ratio": raw_rec.get("pose_detection_ratio", ""),
            "ambiguous_frames": stab_summary.get("ambiguous_frames", ""),
            "unassigned_detections": stab_summary.get("unassigned_detections", ""),
            "corrected_events": stab_summary.get("corrected_events", ""),
            "track_fragmentation_breaks": stab_summary.get("track_fragmentation_breaks", ""),
            "duration_seconds": elapsed,
            "error": "",
        }
    except Exception as exc:
        _safe_unlink(stab_path)
        return {
            **base_row,
            "duration_seconds": round(time.perf_counter() - start_time, 4),
            "error": f"unhandled pipeline exception: {exc}",
        }
    finally:
        gc.collect()


def build_dry_run_summary(
    selected: list[dict[str, str]],
    assets_by_id: dict[str, dict[str, str]],
    dataset_root: Path,
    output_root: Path,
    pose_model_path: Path,
    force: bool,
) -> dict[str, Any]:
    """Inspect expected inputs and existing valid outputs without writing any files."""
    split_counts = Counter(item["training_split"] for item in selected)
    class_counts = Counter(item["canonical_label"] for item in selected)
    source_counts = Counter(item["source_dataset"] for item in selected)

    missing_videos: list[dict[str, str]] = []
    already_valid = 0
    to_process = 0

    for item in selected:
        aid = item["asset_id"]
        split = item["training_split"]
        _, resolve_err = resolve_video_path(dataset_root, assets_by_id.get(aid))
        if resolve_err:
            missing_videos.append({"asset_id": aid, "error": resolve_err})

        if not force:
            raw_p = output_root / "raw" / split / f"{aid}.npz"
            norm_p = output_root / "normalized" / split / f"{aid}.npz"
            stab_p = output_root / "stabilized" / split / f"{aid}.npz"
            if raw_p.is_file() and norm_p.is_file() and stab_p.is_file():
                if validate_existing_triplet(raw_p, norm_p, stab_p)["valid"]:
                    already_valid += 1
                    continue
        to_process += 1

    return {
        "mode": "dry_run",
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "pose_model_path": str(pose_model_path),
        "pose_model_exists": pose_model_path.is_file(),
        "total_eligible_videos": len(selected),
        "unique_classes": len(class_counts),
        "splits": dict(split_counts),
        "sources": dict(source_counts),
        "already_valid_resumable": already_valid,
        "pending_to_process": to_process,
        "unresolved_video_errors": len(missing_videos),
        "unresolved_examples": missing_videos[:10],
        "force_reprocess": force,
        "output_layout": {
            "raw": str(output_root / "raw" / "<split>" / "<asset_id>.npz"),
            "normalized": str(output_root / "normalized" / "<split>" / "<asset_id>.npz"),
            "stabilized": str(output_root / "stabilized" / "<split>" / "<asset_id>.npz"),
            "manifest_csv": str(output_root / "processing_manifest.csv"),
            "summary_json": str(output_root / "processing_summary.json"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pose-model", type=Path, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="optional limit on number of eligible videos to process",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="reprocess videos even if existing outputs pass integrity validation",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and print expected execution summary without writing outputs",
    )
    args = parser.parse_args(argv)

    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    pose_model_path = (
        args.pose_model
        or (
            MEDIAPIPE_POSE_MODEL
            if args.dataset_root == DEFAULT_DATASET_ROOT
            else dataset_root / DEFAULT_POSE_MODEL_REL
        )
    ).resolve()

    manifest_path = dataset_root / "annotations" / "split_manifest.csv"
    assets_path = dataset_root / "annotations" / "assets.csv"
    for required in (manifest_path, assets_path, pose_model_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required input file not found: {required}")

    manifest_rows = read_csv_rows(manifest_path)
    assets_by_id = {
        row["asset_id"].strip(): row
        for row in read_csv_rows(assets_path)
        if row.get("asset_id", "").strip()
    }
    selected = select_eligible_assets(manifest_rows)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        selected = selected[: args.limit]

    if args.dry_run:
        summary = build_dry_run_summary(
            selected,
            assets_by_id,
            dataset_root,
            output_root,
            pose_model_path,
            force=args.force,
        )
        print(json.dumps(summary, indent=2))
        return 0 if summary["unresolved_video_errors"] == 0 else 1

    output_root.mkdir(parents=True, exist_ok=True)
    pose_model_bytes = pose_model_path.read_bytes()
    out_manifest_csv = output_root / "processing_manifest.csv"
    out_summary_json = output_root / "processing_summary.json"

    results_by_id: dict[str, dict[str, Any]] = {}
    if out_manifest_csv.is_file() and not args.force:
        for prev_row in read_csv_rows(out_manifest_csv):
            aid = prev_row.get("asset_id", "").strip()
            if aid:
                results_by_id[aid] = prev_row

    run_start = time.perf_counter()

    for idx, item in enumerate(selected, start=1):
        video_path, resolve_err = resolve_video_path(
            dataset_root, assets_by_id.get(item["asset_id"])
        )
        row = process_single_asset(
            item,
            video_path,
            resolve_err,
            pose_model_bytes,
            output_root,
            force=args.force,
        )
        results_by_id[item["asset_id"]] = row
        ordered_rows = [
            results_by_id[s["asset_id"]] for s in selected if s["asset_id"] in results_by_id
        ]
        _write_manifest_atomic(out_manifest_csv, ordered_rows)
        print(
            f"[{idx}/{len(selected)}] {item['asset_id']} ({item['training_split']}/{item['canonical_label']}) "
            f"-> {row['status']} frames={row['frames']} err={row['error'] or '-'}"
        )

    results = [results_by_id[s["asset_id"]] for s in selected]

    total_elapsed = round(time.perf_counter() - run_start, 4)
    status_counts = Counter(r["status"] for r in results)
    error_rows = [
        {
            "asset_id": r["asset_id"],
            "training_split": r["training_split"],
            "canonical_label": r["canonical_label"],
            "error": r["error"],
        }
        for r in results
        if r["status"] == "error"
    ]
    summary_payload = {
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "pose_model_path": str(pose_model_path),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "stabilization_params": {
            "max_displacement": MAX_DISPLACEMENT,
            "ambiguity_margin": AMBIGUITY_MARGIN,
            "handedness_soft_penalty": HANDEDNESS_SOFT_PENALTY,
            "max_gap_frames": MAX_GAP_FRAMES,
        },
        "total_selected": len(selected),
        "status_counts": dict(status_counts),
        "total_frames_valid": sum(
            int(r["frames"]) for r in results if r["status"] in {"ok", "skipped_validated"}
        ),
        "total_duration_seconds": total_elapsed,
        "error_count": len(error_rows),
        "errors": error_rows,
        "manifest_csv": str(out_manifest_csv),
    }
    _write_json_atomic(out_summary_json, summary_payload)
    print(json.dumps(summary_payload, indent=2))
    return 0 if not error_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
