#!/usr/bin/env python3
"""Detailed statistical, structural, and visual inspection of pilot landmark NPZs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import OUTPUT_ROOT

DEFAULT_INPUT_DIR = OUTPUT_ROOT / "landmark_pilot"
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "landmark_inspection"

POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

EXPECTED_DTYPES = {
    "frame_indices": np.dtype("int32"),
    "timestamps_ms": np.dtype("int64"),
    "hand_landmarks": np.dtype("float32"),
    "hand_mask": np.dtype("bool"),
    "frame_has_hand": np.dtype("bool"),
    "hand_handedness_score": np.dtype("float32"),
    "pose_detected": np.dtype("bool"),
    "pose_landmarks": np.dtype("float32"),
    "pose_visibility": np.dtype("float32"),
    "pose_presence": np.dtype("float32"),
    "pose_landmark_mask": np.dtype("bool"),
}

ABRUPT_JUMP_THRESHOLD_2D = 0.15


def _scalar_str(arr: np.ndarray) -> str:
    return str(arr.item()) if arr.ndim == 0 else str(arr)


def _describe_array(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "p50": 0.0}
    return {
        "count": int(values.size),
        "min": round(float(np.min(values)), 6),
        "max": round(float(np.max(values)), 6),
        "mean": round(float(np.mean(values)), 6),
        "std": round(float(np.std(values)), 6),
        "p01": round(float(np.percentile(values, 1)), 6),
        "p50": round(float(np.percentile(values, 50)), 6),
        "p99": round(float(np.percentile(values, 99)), 6),
    }


def _missing_runs(has_hand: np.ndarray) -> dict[str, Any]:
    """Identify missing-hand runs, distinguishing leading/trailing vs mid-clip gaps."""
    missing = ~has_hand
    runs: list[tuple[int, int, int]] = []
    in_run = False
    start = 0
    for idx, is_miss in enumerate(missing):
        if is_miss and not in_run:
            in_run = True
            start = idx
        elif not is_miss and in_run:
            runs.append((start, idx - 1, idx - start))
            in_run = False
    if in_run:
        runs.append((start, len(missing) - 1, len(missing) - start))

    n_frames = len(has_hand)
    mid_runs = [r for r in runs if r[0] > 0 and r[1] < n_frames - 1]
    return {
        "total_runs": len(runs),
        "max_gap_frames": max((r[2] for r in runs), default=0),
        "mean_gap_frames": round(float(np.mean([r[2] for r in runs])), 2) if runs else 0.0,
        "mid_clip_gap_count": len(mid_runs),
        "max_mid_clip_gap_frames": max((r[2] for r in mid_runs), default=0),
        "runs": [{"start": s, "end": e, "length": ln} for s, e, ln in runs],
    }


def _verify_npz_structure(archive: Any, filename: str) -> dict[str, Any]:
    """Verify shapes, dtypes, and finiteness without modifying data."""
    issues: list[str] = []
    t_len = int(archive["frame_indices"].shape[0]) if "frame_indices" in archive.files else -1
    expected_shapes = {
        "frame_indices": (t_len,),
        "timestamps_ms": (t_len,),
        "hand_landmarks": (t_len, 2, 21, 3),
        "hand_mask": (t_len, 2),
        "frame_has_hand": (t_len,),
        "hand_handedness": (t_len, 2),
        "hand_handedness_score": (t_len, 2),
        "pose_detected": (t_len,),
        "pose_landmarks": (t_len, 33, 3),
        "pose_visibility": (t_len, 33),
        "pose_presence": (t_len, 33),
        "pose_landmark_mask": (t_len, 33),
    }
    schema_info: dict[str, dict[str, Any]] = {}
    for key in archive.files:
        arr = archive[key]
        schema_info[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}

    for key, exp_shape in expected_shapes.items():
        if key not in archive.files:
            issues.append(f"{filename}: missing array '{key}'")
            continue
        arr = archive[key]
        if tuple(arr.shape) != exp_shape:
            issues.append(f"{filename}: '{key}' shape {arr.shape} != {exp_shape}")
        if key in EXPECTED_DTYPES and arr.dtype != EXPECTED_DTYPES[key]:
            issues.append(f"{filename}: '{key}' dtype {arr.dtype} != {EXPECTED_DTYPES[key]}")
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
            if not np.isfinite(arr).all():
                issues.append(f"{filename}: non-finite values in '{key}'")

    return {"valid": len(issues) == 0, "issues": issues, "schema": schema_info}


def inspect_all(input_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load and analyze all NPZ files in `input_dir`."""
    npz_paths = sorted(input_dir.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files found in {input_dir}")

    schema_checks: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    timeline_data: list[dict[str, Any]] = []

    hand_xyz_valid: list[np.ndarray] = []
    pose_xyz_valid: list[np.ndarray] = []
    pose_xyz_all_detected: list[np.ndarray] = []
    pose_vis_all: list[np.ndarray] = []
    pose_pres_all: list[np.ndarray] = []
    pose_mask_rows: list[np.ndarray] = []
    pose_vis_rows: list[np.ndarray] = []
    pose_pres_rows: list[np.ndarray] = []

    handedness_counts = {"Left": 0, "Right": 0, "Empty": 0, "Other": 0}
    slot0_intended_matches = 0
    slot0_mismatches = 0
    slot1_intended_matches = 0
    slot1_mismatches = 0
    hand_steps_2d_all: list[np.ndarray] = []
    hand_steps_3d_all: list[np.ndarray] = []
    pose_wrist_steps_2d_all: list[np.ndarray] = []
    jump_events: list[dict[str, Any]] = []
    load_errors: list[dict[str, str]] = []

    for npz_path in npz_paths:
        try:
            with np.load(npz_path, allow_pickle=False) as arc:
                chk = _verify_npz_structure(arc, npz_path.name)
                schema_checks.append({"file": npz_path.name, "valid": chk["valid"], "issues": chk["issues"]})
                if not chk["valid"]:
                    load_errors.append({"file": npz_path.name, "error": "; ".join(chk["issues"])})
                    continue

                asset_id = _scalar_str(arc["asset_id"])
                label = _scalar_str(arc["canonical_label"])
                split = _scalar_str(arc["training_split"])
                fps = float(arc["fps"].item())
                hand_lms = arc["hand_landmarks"]
                hand_mask = arc["hand_mask"]
                frame_has_hand = arc["frame_has_hand"]
                handedness = arc["hand_handedness"]
                pose_detected = arc["pose_detected"]
                pose_lms = arc["pose_landmarks"]
                pose_vis = arc["pose_visibility"]
                pose_pres = arc["pose_presence"]
                pose_mask = arc["pose_landmark_mask"]
        except (OSError, ValueError, KeyError) as exc:
            load_errors.append({"file": npz_path.name, "error": str(exc)})
            continue

        t_frames = int(hand_lms.shape[0])
        frames_with_hands = int(frame_has_hand.sum())
        frames_two_hands = int((hand_mask.sum(axis=1) >= 2).sum())
        slot0_det = int(hand_mask[:, 0].sum())
        slot1_det = int(hand_mask[:, 1].sum())

        # Handedness distribution and slot-consistency checks.
        for t in range(t_frames):
            for slot in (0, 1):
                lbl = str(handedness[t, slot]).strip()
                if not hand_mask[t, slot]:
                    handedness_counts["Empty"] += 1
                    continue
                if lbl == "Left":
                    handedness_counts["Left"] += 1
                elif lbl == "Right":
                    handedness_counts["Right"] += 1
                else:
                    handedness_counts["Other"] += 1

                if slot == 0:
                    if lbl == "Left":
                        slot0_intended_matches += 1
                    else:
                        slot0_mismatches += 1
                else:
                    if lbl == "Right":
                        slot1_intended_matches += 1
                    else:
                        slot1_mismatches += 1

        # Coordinate slices (raw, unmodified).
        if hand_mask.any():
            hand_xyz_valid.append(hand_lms[hand_mask].reshape(-1, 3))
        if pose_mask.any():
            pose_xyz_valid.append(pose_lms[pose_mask].reshape(-1, 3))
        if pose_detected.any():
            pose_xyz_all_detected.append(pose_lms[pose_detected].reshape(-1, 3))
            pose_vis_all.append(pose_vis[pose_detected].reshape(-1))
            pose_pres_all.append(pose_pres[pose_detected].reshape(-1))

        pose_mask_rows.append(pose_mask.mean(axis=0))
        pose_vis_rows.append(pose_vis.mean(axis=0))
        pose_pres_rows.append(pose_pres.mean(axis=0))

        # Temporal continuity: missing-hand runs + consecutive valid-frame landmark deltas.
        gaps = _missing_runs(frame_has_hand)
        vid_steps_2d: list[float] = []
        vid_steps_3d: list[float] = []
        vid_jumps = 0
        for slot in (0, 1):
            for t in range(t_frames - 1):
                if hand_mask[t, slot] and hand_mask[t + 1, slot]:
                    diff = hand_lms[t + 1, slot] - hand_lms[t, slot]
                    d2 = float(np.linalg.norm(diff[:, :2], axis=-1).mean())
                    d3 = float(np.linalg.norm(diff, axis=-1).mean())
                    vid_steps_2d.append(d2)
                    vid_steps_3d.append(d3)
                    if d2 > ABRUPT_JUMP_THRESHOLD_2D:
                        vid_jumps += 1
                        jump_events.append({
                            "asset_id": asset_id,
                            "canonical_label": label,
                            "slot": slot,
                            "frame_from": t,
                            "frame_to": t + 1,
                            "mean_step_2d": round(d2, 4),
                        })

        if vid_steps_2d:
            hand_steps_2d_all.append(np.asarray(vid_steps_2d, dtype=np.float32))
            hand_steps_3d_all.append(np.asarray(vid_steps_3d, dtype=np.float32))

        for wrist_idx in (15, 16):
            valid_w = pose_mask[:-1, wrist_idx] & pose_mask[1:, wrist_idx]
            if valid_w.any():
                w_diff = pose_lms[1:, wrist_idx, :2][valid_w] - pose_lms[:-1, wrist_idx, :2][valid_w]
                pose_wrist_steps_2d_all.append(np.linalg.norm(w_diff, axis=-1).astype(np.float32))

        video_rows.append({
            "asset_id": asset_id,
            "canonical_label": label,
            "training_split": split,
            "frames": t_frames,
            "fps": round(fps, 3),
            "hand_detection_ratio": round(frames_with_hands / t_frames, 4),
            "two_hands_ratio": round(frames_two_hands / t_frames, 4),
            "slot0_missing_ratio": round(1.0 - (slot0_det / t_frames), 4),
            "slot1_missing_ratio": round(1.0 - (slot1_det / t_frames), 4),
            "pose_detected_ratio": round(float(pose_detected.mean()), 4),
            "pose_wrist_left_valid_ratio": round(float(pose_mask[:, 15].mean()), 4),
            "pose_wrist_right_valid_ratio": round(float(pose_mask[:, 16].mean()), 4),
            "max_missing_hand_gap": gaps["max_gap_frames"],
            "mid_clip_missing_gaps": gaps["mid_clip_gap_count"],
            "max_mid_clip_gap": gaps["max_mid_clip_gap_frames"],
            "mean_hand_step_2d": round(float(np.mean(vid_steps_2d)), 5) if vid_steps_2d else 0.0,
            "max_hand_step_2d": round(float(np.max(vid_steps_2d)), 5) if vid_steps_2d else 0.0,
            "abrupt_hand_jumps": vid_jumps,
        })

        timeline_data.append({
            "asset_id": asset_id,
            "canonical_label": label,
            "hand_count": hand_mask.sum(axis=1).astype(np.int32),
            "slot0": hand_mask[:, 0],
            "slot1": hand_mask[:, 1],
        })

    df_videos = pd.DataFrame(video_rows)
    df_class = (
        df_videos.groupby("canonical_label", as_index=False)
        .agg(
            videos=("asset_id", "count"),
            total_frames=("frames", "sum"),
            mean_hand_detection_ratio=("hand_detection_ratio", "mean"),
            mean_two_hands_ratio=("two_hands_ratio", "mean"),
            mean_slot0_missing_ratio=("slot0_missing_ratio", "mean"),
            mean_slot1_missing_ratio=("slot1_missing_ratio", "mean"),
            mean_left_wrist_valid_ratio=("pose_wrist_left_valid_ratio", "mean"),
            mean_right_wrist_valid_ratio=("pose_wrist_right_valid_ratio", "mean"),
            total_abrupt_jumps=("abrupt_hand_jumps", "sum"),
        )
        .round(4)
    )

    pose_validity_matrix = np.vstack(pose_mask_rows)
    pose_vis_matrix = np.vstack(pose_vis_rows)
    pose_pres_matrix = np.vstack(pose_pres_rows)

    pose_lm_stats = []
    for lm_idx, lm_name in enumerate(POSE_LANDMARK_NAMES):
        valid_ratio = float(pose_validity_matrix[:, lm_idx].mean())
        pose_lm_stats.append({
            "index": lm_idx,
            "name": lm_name,
            "valid_ratio": round(valid_ratio, 4),
            "missing_ratio": round(1.0 - valid_ratio, 4),
            "mean_visibility": round(float(pose_vis_matrix[:, lm_idx].mean()), 4),
            "mean_presence": round(float(pose_pres_matrix[:, lm_idx].mean()), 4),
        })
    df_pose_lm = pd.DataFrame(pose_lm_stats)

    hand_pts = np.vstack(hand_xyz_valid) if hand_xyz_valid else np.empty((0, 3), dtype=np.float32)
    pose_pts = np.vstack(pose_xyz_valid) if pose_xyz_valid else np.empty((0, 3), dtype=np.float32)
    pose_raw_pts = np.vstack(pose_xyz_all_detected) if pose_xyz_all_detected else np.empty((0, 3), dtype=np.float32)
    vis_flat = np.concatenate(pose_vis_all) if pose_vis_all else np.empty((0,), dtype=np.float32)
    pres_flat = np.concatenate(pose_pres_all) if pose_pres_all else np.empty((0,), dtype=np.float32)
    steps_2d = np.concatenate(hand_steps_2d_all) if hand_steps_2d_all else np.empty((0,), dtype=np.float32)
    steps_3d = np.concatenate(hand_steps_3d_all) if hand_steps_3d_all else np.empty((0,), dtype=np.float32)
    wrist_steps_2d = np.concatenate(pose_wrist_steps_2d_all) if pose_wrist_steps_2d_all else np.empty((0,), dtype=np.float32)

    hand_outliers = {
        "x_below_0": int((hand_pts[:, 0] < 0.0).sum()) if hand_pts.size else 0,
        "x_above_1": int((hand_pts[:, 0] > 1.0).sum()) if hand_pts.size else 0,
        "y_below_0": int((hand_pts[:, 1] < 0.0).sum()) if hand_pts.size else 0,
        "y_above_1": int((hand_pts[:, 1] > 1.0).sum()) if hand_pts.size else 0,
        "total_detected_landmarks": int(hand_pts.shape[0]),
    }
    pose_raw_outliers = {
        "x_outside_0_1": int(((pose_raw_pts[:, 0] < 0.0) | (pose_raw_pts[:, 0] > 1.0)).sum()) if pose_raw_pts.size else 0,
        "y_outside_0_1": int(((pose_raw_pts[:, 1] < 0.0) | (pose_raw_pts[:, 1] > 1.0)).sum()) if pose_raw_pts.size else 0,
        "total_raw_landmarks": int(pose_raw_pts.shape[0]),
    }

    report = {
        "input_dir": str(input_dir),
        "files_found": len(npz_paths),
        "files_loaded": len(video_rows),
        "load_errors": load_errors,
        "schema_validation": {
            "all_valid": all(s["valid"] for s in schema_checks),
            "checks": schema_checks,
        },
        "hand_detection_analysis": {
            "overall_mean_hand_detection_ratio": round(float(df_videos["hand_detection_ratio"].mean()), 4),
            "overall_mean_slot0_missing_ratio": round(float(df_videos["slot0_missing_ratio"].mean()), 4),
            "overall_mean_slot1_missing_ratio": round(float(df_videos["slot1_missing_ratio"].mean()), 4),
            "handedness_counts": handedness_counts,
            "slot_handedness_consistency": {
                "slot0_left_matches": slot0_intended_matches,
                "slot0_non_left_mismatches": slot0_mismatches,
                "slot1_right_matches": slot1_intended_matches,
                "slot1_non_right_mismatches": slot1_mismatches,
            },
            "per_class": df_class.to_dict(orient="records"),
            "per_video": video_rows,
        },
        "pose_landmark_analysis": {
            "per_landmark": pose_lm_stats,
            "high_missing_landmarks_over_70pct": df_pose_lm[df_pose_lm["missing_ratio"] > 0.70][
                ["index", "name", "missing_ratio", "mean_visibility", "mean_presence"]
            ].to_dict(orient="records"),
            "visibility_distribution": _describe_array(vis_flat),
            "presence_distribution": _describe_array(pres_flat),
        },
        "coordinate_distributions": {
            "hands_valid": {
                "x": _describe_array(hand_pts[:, 0]) if hand_pts.size else {},
                "y": _describe_array(hand_pts[:, 1]) if hand_pts.size else {},
                "z": _describe_array(hand_pts[:, 2]) if hand_pts.size else {},
                "edge_out_of_unit_box_counts": hand_outliers,
            },
            "pose_valid_masked": {
                "x": _describe_array(pose_pts[:, 0]) if pose_pts.size else {},
                "y": _describe_array(pose_pts[:, 1]) if pose_pts.size else {},
                "z": _describe_array(pose_pts[:, 2]) if pose_pts.size else {},
            },
            "pose_all_raw_detected": {
                "x": _describe_array(pose_raw_pts[:, 0]) if pose_raw_pts.size else {},
                "y": _describe_array(pose_raw_pts[:, 1]) if pose_raw_pts.size else {},
                "z": _describe_array(pose_raw_pts[:, 2]) if pose_raw_pts.size else {},
                "out_of_unit_box_counts": pose_raw_outliers,
            },
        },
        "temporal_continuity": {
            "abrupt_jump_threshold_2d": ABRUPT_JUMP_THRESHOLD_2D,
            "hand_step_2d_distribution": _describe_array(steps_2d),
            "hand_step_3d_distribution": _describe_array(steps_3d),
            "pose_wrist_step_2d_distribution": _describe_array(wrist_steps_2d),
            "total_abrupt_hand_jumps": len(jump_events),
            "top_abrupt_jumps": sorted(jump_events, key=lambda x: x["mean_step_2d"], reverse=True)[:15],
        },
    }

    arrays_for_plots = {
        "pose_validity_matrix": pose_validity_matrix,
        "hand_pts": hand_pts,
        "pose_pts": pose_pts,
        "steps_2d": steps_2d,
        "vis_flat": vis_flat,
        "pres_flat": pres_flat,
    }
    return report, timeline_data, arrays_for_plots


def generate_plots(
    output_dir: Path,
    report: dict[str, Any],
    timeline_data: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
) -> list[str]:
    """Save diagnostic PNG plots and return their file paths."""
    saved: list[str] = []

    # 1. Hand detection timeline across all 20 videos.
    max_t = max(len(t["hand_count"]) for t in timeline_data)
    mat = np.full((len(timeline_data), max_t), np.nan)
    y_labels = []
    for i, item in enumerate(timeline_data):
        hc = item["hand_count"]
        mat[i, : len(hc)] = hc
        y_labels.append(f"{item['asset_id']} ({item['canonical_label']})")

    fig, ax = plt.subplots(figsize=(12, 7))
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#4c78a8", "#2ca02c"])
    cmap.set_bad(color="white")
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Frame index")
    ax.set_title("Hand Detection Timeline per Video (0 = missing, 1 = 1 hand, 2 = 2 hands)")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["0 hands", "1 hand", "2 hands"])
    fig.tight_layout()
    p1 = output_dir / "hand_detection_timeline.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Pose landmark validity heatmap (videos x 33 landmarks).
    fig, ax = plt.subplots(figsize=(14, 7))
    im = ax.imshow(arrays["pose_validity_matrix"], aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xticks(range(len(POSE_LANDMARK_NAMES)))
    ax.set_xticklabels(
        [f"{i}:{n}" for i, n in enumerate(POSE_LANDMARK_NAMES)],
        rotation=65,
        ha="right",
        fontsize=7,
    )
    ax.set_title("MediaPipe Pose Landmark Validity Ratio (visibility>=0.5, presence>=0.5, in-frame)")
    fig.colorbar(im, ax=ax, label="Valid frame ratio")
    fig.tight_layout()
    p2 = output_dir / "pose_landmark_validity_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Coordinate distributions (Hands vs Pose valid x, y, z).
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    coord_names = ["x", "y", "z"]
    for idx, cname in enumerate(coord_names):
        ax = axes[idx]
        if arrays["hand_pts"].size:
            ax.hist(arrays["hand_pts"][:, idx], bins=50, alpha=0.6, density=True, label="Hands (valid)")
        if arrays["pose_pts"].size:
            ax.hist(arrays["pose_pts"][:, idx], bins=50, alpha=0.5, density=True, label="Pose (valid)")
        ax.set_title(f"{cname}-coordinate distribution")
        ax.set_xlabel(cname)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle("Raw Coordinate Distributions: Hands vs Pose (Valid Landmarks)")
    fig.tight_layout()
    p3 = output_dir / "coordinate_distributions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Per-class detection comparison.
    df_c = pd.DataFrame(report["hand_detection_analysis"]["per_class"])
    x = np.arange(len(df_c))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width, df_c["mean_hand_detection_ratio"], width, label="Hands (>=1)")
    ax.bar(x, df_c["mean_two_hands_ratio"], width, label="Two hands")
    ax.bar(
        x + width,
        np.maximum(df_c["mean_left_wrist_valid_ratio"], df_c["mean_right_wrist_valid_ratio"]),
        width,
        label="Pose max(L/R wrist valid)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df_c["canonical_label"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Frame ratio")
    ax.set_title("Per-Class Detection Comparison (Hands vs Pose Wrists)")
    ax.legend()
    fig.tight_layout()
    p4 = output_dir / "per_class_detection_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Pose visibility vs presence & hand temporal step-size distribution.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if arrays["vis_flat"].size and arrays["pres_flat"].size:
        axes[0].hist(arrays["vis_flat"], bins=40, alpha=0.6, label="visibility")
        axes[0].hist(arrays["pres_flat"], bins=40, alpha=0.5, label="presence")
        axes[0].axvline(0.5, color="red", linestyle="--", linewidth=1, label="threshold=0.5")
        axes[0].set_title("Pose Visibility vs Presence Distribution")
        axes[0].set_xlabel("Score")
        axes[0].set_ylabel("Landmark count")
        axes[0].legend(fontsize=8)
    if arrays["steps_2d"].size:
        axes[1].hist(arrays["steps_2d"], bins=50, color="#4c78a8")
        axes[1].axvline(ABRUPT_JUMP_THRESHOLD_2D, color="red", linestyle="--", linewidth=1,
                        label=f"jump>{ABRUPT_JUMP_THRESHOLD_2D}")
        axes[1].set_title("Consecutive Valid-Frame Hand Step (2D)")
        axes[1].set_xlabel("Mean Euclidean step per landmark")
        axes[1].set_ylabel("Transitions")
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    p5 = output_dir / "pose_confidence_and_temporal_steps.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    return saved


def format_text_report(report: dict[str, Any], plot_paths: list[str]) -> str:
    """Render a concise, structured plain-text inspection report."""
    lines: list[str] = []
    lines.append("LANDMARK PILOT INSPECTION REPORT")
    lines.append("=" * 60)
    lines.append(f"Input directory : {report['input_dir']}")
    lines.append(f"Files loaded    : {report['files_loaded']}/{report['files_found']}")
    lines.append(f"Schema valid    : {report['schema_validation']['all_valid']}")
    lines.append(f"Load errors     : {len(report['load_errors'])}")

    hd = report["hand_detection_analysis"]
    lines.append("\n1. HAND DETECTION & HANDEDNESS")
    lines.append(f"  Mean hand detection ratio : {hd['overall_mean_hand_detection_ratio']:.4f}")
    lines.append(f"  Mean slot 0 missing ratio : {hd['overall_mean_slot0_missing_ratio']:.4f}")
    lines.append(f"  Mean slot 1 missing ratio : {hd['overall_mean_slot1_missing_ratio']:.4f}")
    lines.append(f"  Handedness counts         : {hd['handedness_counts']}")
    lines.append(f"  Slot consistency          : {hd['slot_handedness_consistency']}")

    lines.append("\n  Per-class summary:")
    for row in hd["per_class"]:
        lines.append(
            f"    {row['canonical_label']:8s} | videos={row['videos']} | "
            f"hand_det={row['mean_hand_detection_ratio']:.2%} | "
            f"2hands={row['mean_two_hands_ratio']:.2%} | "
            f"slot0_miss={row['mean_slot0_missing_ratio']:.2%} | "
            f"slot1_miss={row['mean_slot1_missing_ratio']:.2%} | "
            f"jumps={row['total_abrupt_jumps']}"
        )

    pa = report["pose_landmark_analysis"]
    lines.append("\n2. POSE LANDMARK VALIDITY & CONFIDENCE")
    lines.append(f"  Visibility dist : {pa['visibility_distribution']}")
    lines.append(f"  Presence dist   : {pa['presence_distribution']}")
    lines.append("  High-missing landmarks (>70% invalid):")
    for lm in pa["high_missing_landmarks_over_70pct"]:
        lines.append(
            f"    [{lm['index']:2d}] {lm['name']:18s} | missing={lm['missing_ratio']:.2%} | "
            f"vis={lm['mean_visibility']:.3f} | pres={lm['mean_presence']:.3f}"
        )

    cd = report["coordinate_distributions"]
    lines.append("\n3. COORDINATE DISTRIBUTIONS (RAW, UNNORMALIZED)")
    lines.append(f"  Hands (valid)        : {cd['hands_valid']}")
    lines.append(f"  Pose (valid masked)  : {cd['pose_valid_masked']}")
    lines.append(f"  Pose (all raw)       : {cd['pose_all_raw_detected']}")

    tc = report["temporal_continuity"]
    lines.append("\n4. TEMPORAL CONTINUITY")
    lines.append(f"  Hand 2D step dist    : {tc['hand_step_2d_distribution']}")
    lines.append(f"  Pose wrist 2D step   : {tc['pose_wrist_step_2d_distribution']}")
    lines.append(
        f"  Abrupt hand jumps (>{tc['abrupt_jump_threshold_2d']}): {tc['total_abrupt_hand_jumps']}"
    )
    for j in tc["top_abrupt_jumps"][:5]:
        lines.append(
            f"    {j['asset_id']} ({j['canonical_label']}) slot={j['slot']} "
            f"{j['frame_from']}->{j['frame_to']} step_2d={j['mean_step_2d']}"
        )

    lines.append("\n5. GENERATED PLOTS")
    for p in plot_paths:
        lines.append(f"  - {p}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report, timeline_data, arrays = inspect_all(input_dir)
    plot_paths = generate_plots(output_dir, report, timeline_data, arrays)
    report["plots"] = plot_paths

    json_path = output_dir / "inspection_report.json"
    txt_path = output_dir / "inspection_report.txt"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    txt_text = format_text_report(report, plot_paths)
    txt_path.write_text(txt_text, encoding="utf-8")

    print(txt_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved text report: {txt_path}")
    return 0 if not report["load_errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
