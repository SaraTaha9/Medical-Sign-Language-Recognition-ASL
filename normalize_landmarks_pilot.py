#!/usr/bin/env python3
"""Create and compare normalized landmark representations for the 20 pilot videos."""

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

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import OUTPUT_ROOT

DEFAULT_INPUT_DIR = OUTPUT_ROOT / "landmark_pilot"
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "normalized_landmark_pilot"

NUM_UPPER_POSE = 17
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
HAND_WRIST_IDX = 0
HAND_MIDDLE_MCP_IDX = 9
MIN_SCALE_EPS = 1e-6

ABRUPT_GLOBAL_JUMP_THRESHOLD = 0.35  # shoulder-widths per frame
ABRUPT_LOCAL_JUMP_THRESHOLD = 0.50   # palm-scales per frame
ABRUPT_POSE_JUMP_THRESHOLD = 0.25    # shoulder-widths per frame

VALIDITY_MASK_COLUMNS = [
    "shoulder_valid",
    "hand_slot0_local_valid",
    "hand_slot1_local_valid",
    "hand_slot0_global_valid",
    "hand_slot1_global_valid",
]


def _scalar_str(arr: np.ndarray) -> str:
    return str(arr.item()) if arr.ndim == 0 else str(arr)


def _describe(values: np.ndarray) -> dict[str, float]:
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


def _compute_valid_step_distances(
    coords: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """Compute consecutive-frame L2 step sizes only across adjacent valid frames."""
    pair_valid = valid_mask[:-1] & valid_mask[1:]
    valid_indices = np.where(pair_valid)[0]
    if valid_indices.size == 0:
        return np.empty((0,), dtype=np.float32), []
    diffs = coords[valid_indices + 1] - coords[valid_indices]
    if diffs.ndim == 3:
        # (N, J, D) -> mean L2 across landmarks per transition
        dists = np.linalg.norm(diffs, axis=-1).mean(axis=-1)
    else:
        # (N, D) -> L2 per transition
        dists = np.linalg.norm(diffs, axis=-1)
    return dists.astype(np.float32), valid_indices.tolist()


def normalize_single_npz(
    npz_path: Path, output_dir: Path
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Normalize Pose (0-16) and Hands for one video without altering raw NPZ."""
    with np.load(npz_path, allow_pickle=False) as arc:
        asset_id = _scalar_str(arc["asset_id"])
        canonical_label = _scalar_str(arc["canonical_label"])
        training_split = _scalar_str(arc["training_split"])
        frame_indices = arc["frame_indices"].astype(np.int32)
        timestamps_ms = arc["timestamps_ms"].astype(np.int64)

        hand_raw = arc["hand_landmarks"].astype(np.float32)
        hand_mask = arc["hand_mask"].astype(np.bool_)
        hand_handedness = arc["hand_handedness"].astype("<U5")
        hand_handedness_score = arc["hand_handedness_score"].astype(np.float32)

        pose_raw_17 = arc["pose_landmarks"][:, :NUM_UPPER_POSE, :].astype(np.float32)
        pose_vis_17 = arc["pose_visibility"][:, :NUM_UPPER_POSE].astype(np.float32)
        pose_pres_17 = arc["pose_presence"][:, :NUM_UPPER_POSE].astype(np.float32)
        pose_mask_17 = arc["pose_landmark_mask"][:, :NUM_UPPER_POSE].astype(np.bool_)

    t_frames = int(frame_indices.shape[0])

    # 1. Pose shoulder reference (landmarks 11 and 12) and Pose normalization (0-16).
    both_shoulders_present = pose_mask_17[:, LEFT_SHOULDER_IDX] & pose_mask_17[:, RIGHT_SHOULDER_IDX]
    left_sh = pose_raw_17[:, LEFT_SHOULDER_IDX, :]
    right_sh = pose_raw_17[:, RIGHT_SHOULDER_IDX, :]

    raw_shoulder_center = 0.5 * (left_sh[:, :2] + right_sh[:, :2])
    raw_shoulder_width = np.linalg.norm(left_sh[:, :2] - right_sh[:, :2], axis=-1)
    raw_shoulder_z_mid = 0.5 * (left_sh[:, 2] + right_sh[:, 2])

    shoulder_valid_mask = (both_shoulders_present & (raw_shoulder_width > MIN_SCALE_EPS)).astype(np.bool_)

    shoulder_center = np.zeros((t_frames, 2), dtype=np.float32)
    shoulder_width = np.zeros((t_frames,), dtype=np.float32)
    shoulder_center[shoulder_valid_mask] = raw_shoulder_center[shoulder_valid_mask]
    shoulder_width[shoulder_valid_mask] = raw_shoulder_width[shoulder_valid_mask]

    pose_norm_valid = shoulder_valid_mask[:, None] & pose_mask_17
    normalized_pose_xy = np.zeros((t_frames, NUM_UPPER_POSE, 2), dtype=np.float32)
    normalized_pose_z = np.zeros((t_frames, NUM_UPPER_POSE), dtype=np.float32)

    for t in range(t_frames):
        if not shoulder_valid_mask[t]:
            continue
        w = shoulder_width[t]
        valid_j = pose_mask_17[t]
        normalized_pose_xy[t, valid_j] = (pose_raw_17[t, valid_j, :2] - shoulder_center[t]) / w
        normalized_pose_z[t, valid_j] = (pose_raw_17[t, valid_j, 2] - raw_shoulder_z_mid[t]) / w

    # 2. Hand normalization: local (wrist-centered, palm-scaled) + global wrist (shoulder-relative).
    hand_scale = np.zeros((t_frames, 2), dtype=np.float32)
    hand_local_valid_mask = np.zeros((t_frames, 2), dtype=np.bool_)
    hand_global_valid_mask = np.zeros((t_frames, 2), dtype=np.bool_)
    normalized_hand_local = np.zeros((t_frames, 2, 21, 3), dtype=np.float32)
    normalized_hand_global = np.zeros((t_frames, 2, 2), dtype=np.float32)

    for t in range(t_frames):
        for slot in (0, 1):
            if not hand_mask[t, slot]:
                continue
            pts = hand_raw[t, slot]  # (21, 3)
            wrist = pts[HAND_WRIST_IDX]
            mid_mcp = pts[HAND_MIDDLE_MCP_IDX]
            palm_dist = float(np.linalg.norm(mid_mcp - wrist))
            if palm_dist > MIN_SCALE_EPS:
                hand_scale[t, slot] = np.float32(palm_dist)
                hand_local_valid_mask[t, slot] = True
                normalized_hand_local[t, slot] = (pts - wrist) / np.float32(palm_dist)

            if shoulder_valid_mask[t]:
                hand_global_valid_mask[t, slot] = True
                normalized_hand_global[t, slot] = (
                    wrist[:2] - shoulder_center[t]
                ) / shoulder_width[t]

    normalization_validity_masks = np.stack(
        [
            shoulder_valid_mask,
            hand_local_valid_mask[:, 0],
            hand_local_valid_mask[:, 1],
            hand_global_valid_mask[:, 0],
            hand_global_valid_mask[:, 1],
        ],
        axis=1,
    ).astype(np.bool_)

    out_path = output_dir / f"{asset_id}.npz"
    np.savez_compressed(
        out_path,
        asset_id=np.asarray(asset_id),
        canonical_label=np.asarray(canonical_label),
        training_split=np.asarray(training_split),
        frame_indices=frame_indices,
        timestamps_ms=timestamps_ms,
        normalized_pose_xy=normalized_pose_xy,
        normalized_pose_z=normalized_pose_z,
        pose_landmark_mask=pose_mask_17,
        pose_visibility=pose_vis_17,
        pose_presence=pose_pres_17,
        normalized_hand_local=normalized_hand_local,
        normalized_hand_global=normalized_hand_global,
        hand_landmarks_raw=hand_raw,
        hand_mask=hand_mask,
        hand_handedness=hand_handedness,
        hand_handedness_score=hand_handedness_score,
        shoulder_center=shoulder_center,
        shoulder_width=shoulder_width,
        hand_scale=hand_scale,
        normalization_validity_masks=normalization_validity_masks,
    )

    validation = validate_normalized_npz(out_path, t_frames)

    # Temporal continuity & abrupt-jump flagging (valid consecutive frames only; no smoothing).
    abrupt_flags: list[dict[str, Any]] = []
    local_steps_all: list[np.ndarray] = []
    global_steps_all: list[np.ndarray] = []
    for slot in (0, 1):
        l_steps, l_idx = _compute_valid_step_distances(
            normalized_hand_local[:, slot], hand_local_valid_mask[:, slot]
        )
        if l_steps.size:
            local_steps_all.append(l_steps)
            for step_val, t_idx in zip(l_steps.tolist(), l_idx):
                if step_val > ABRUPT_LOCAL_JUMP_THRESHOLD:
                    abrupt_flags.append({
                        "type": "hand_local_jump",
                        "asset_id": asset_id,
                        "slot": slot,
                        "frame_from": int(t_idx),
                        "frame_to": int(t_idx + 1),
                        "step_magnitude": round(step_val, 4),
                    })
        g_steps, g_idx = _compute_valid_step_distances(
            normalized_hand_global[:, slot], hand_global_valid_mask[:, slot]
        )
        if g_steps.size:
            global_steps_all.append(g_steps)
            for step_val, t_idx in zip(g_steps.tolist(), g_idx):
                if step_val > ABRUPT_GLOBAL_JUMP_THRESHOLD:
                    abrupt_flags.append({
                        "type": "hand_global_jump",
                        "asset_id": asset_id,
                        "slot": slot,
                        "frame_from": int(t_idx),
                        "frame_to": int(t_idx + 1),
                        "step_magnitude": round(step_val, 4),
                    })

    pose_wrist_steps: list[np.ndarray] = []
    for w_idx in (15, 16):
        p_steps, p_t = _compute_valid_step_distances(
            normalized_pose_xy[:, w_idx, :], pose_norm_valid[:, w_idx]
        )
        if p_steps.size:
            pose_wrist_steps.append(p_steps)
            for step_val, t_idx in zip(p_steps.tolist(), p_t):
                if step_val > ABRUPT_POSE_JUMP_THRESHOLD:
                    abrupt_flags.append({
                        "type": "pose_wrist_jump",
                        "asset_id": asset_id,
                        "landmark_idx": w_idx,
                        "frame_from": int(t_idx),
                        "frame_to": int(t_idx + 1),
                        "step_magnitude": round(step_val, 4),
                    })

    detected_hands_total = int(hand_mask.sum())
    local_valid_total = int(hand_local_valid_mask.sum())
    global_valid_total = int(hand_global_valid_mask.sum())
    shoulder_unavail = int((~shoulder_valid_mask).sum())

    record = {
        "asset_id": asset_id,
        "canonical_label": canonical_label,
        "training_split": training_split,
        "frames": t_frames,
        "output_npz": str(out_path),
        "npz_size_bytes": out_path.stat().st_size,
        "shoulder_unavailable_frames": shoulder_unavail,
        "detected_hand_slots": detected_hands_total,
        "undetected_hand_slots": int(hand_mask.size - detected_hands_total),
        "hand_local_valid_slots": local_valid_total,
        "hand_local_unavailable_among_detected": detected_hands_total - local_valid_total,
        "hand_local_unavailable_total_slots": int(hand_mask.size - local_valid_total),
        "hand_global_valid_slots": global_valid_total,
        "abrupt_flag_count": len(abrupt_flags),
        "abrupt_flags": abrupt_flags,
        "validation": validation,
    }

    arrays = {
        "raw_pose_xy": pose_raw_17[:, :, :2][pose_mask_17],
        "raw_pose_z": pose_raw_17[:, :, 2][pose_mask_17],
        "norm_pose_xy": normalized_pose_xy[pose_norm_valid],
        "norm_pose_z": normalized_pose_z[pose_norm_valid],
        "raw_hand_xyz": hand_raw[hand_mask],
        "norm_hand_local": normalized_hand_local[hand_local_valid_mask],
        "norm_hand_global": normalized_hand_global[hand_global_valid_mask],
        "local_steps": np.concatenate(local_steps_all) if local_steps_all else np.empty((0,), dtype=np.float32),
        "global_steps": np.concatenate(global_steps_all) if global_steps_all else np.empty((0,), dtype=np.float32),
        "pose_wrist_steps": np.concatenate(pose_wrist_steps) if pose_wrist_steps else np.empty((0,), dtype=np.float32),
        # Keep full trajectories for representative plotting
        "full_hand_raw": hand_raw,
        "full_hand_mask": hand_mask,
        "full_hand_local": normalized_hand_local,
        "full_hand_global": normalized_hand_global,
        "full_hand_global_valid": hand_global_valid_mask,
        "full_hand_local_valid": hand_local_valid_mask,
        "full_pose_raw_17": pose_raw_17,
        "full_pose_norm_xy": normalized_pose_xy,
        "full_pose_mask_17": pose_mask_17,
    }
    return record, arrays


def validate_normalized_npz(npz_path: Path, expected_frames: int) -> dict[str, Any]:
    """Validate shapes, dtypes (no object arrays), finiteness, and mask zeroing."""
    issues: list[str] = []
    expected = {
        "frame_indices": ((expected_frames,), np.dtype("int32")),
        "timestamps_ms": ((expected_frames,), np.dtype("int64")),
        "normalized_pose_xy": ((expected_frames, NUM_UPPER_POSE, 2), np.dtype("float32")),
        "normalized_pose_z": ((expected_frames, NUM_UPPER_POSE), np.dtype("float32")),
        "pose_landmark_mask": ((expected_frames, NUM_UPPER_POSE), np.dtype("bool")),
        "pose_visibility": ((expected_frames, NUM_UPPER_POSE), np.dtype("float32")),
        "pose_presence": ((expected_frames, NUM_UPPER_POSE), np.dtype("float32")),
        "normalized_hand_local": ((expected_frames, 2, 21, 3), np.dtype("float32")),
        "normalized_hand_global": ((expected_frames, 2, 2), np.dtype("float32")),
        "hand_landmarks_raw": ((expected_frames, 2, 21, 3), np.dtype("float32")),
        "hand_mask": ((expected_frames, 2), np.dtype("bool")),
        "hand_handedness_score": ((expected_frames, 2), np.dtype("float32")),
        "shoulder_center": ((expected_frames, 2), np.dtype("float32")),
        "shoulder_width": ((expected_frames,), np.dtype("float32")),
        "hand_scale": ((expected_frames, 2), np.dtype("float32")),
        "normalization_validity_masks": ((expected_frames, 5), np.dtype("bool")),
    }

    with np.load(npz_path, allow_pickle=False) as arc:
        for key in arc.files:
            if arc[key].dtype == np.dtype("O"):
                issues.append(f"object array found in key '{key}'")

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
            vm = arc["normalization_validity_masks"]
            sh_ok = vm[:, 0]
            h_loc_ok = vm[:, 1:3]
            h_glob_ok = vm[:, 3:5]
            pose_ok = sh_ok[:, None] & arc["pose_landmark_mask"]

            if (~pose_ok).any() and float(np.abs(arc["normalized_pose_xy"][~pose_ok]).max()) != 0.0:
                issues.append("non-zero normalized_pose_xy where masked invalid")
            if (~h_loc_ok).any() and float(np.abs(arc["normalized_hand_local"][~h_loc_ok]).max()) != 0.0:
                issues.append("non-zero normalized_hand_local where masked invalid")
            if (~h_glob_ok).any() and float(np.abs(arc["normalized_hand_global"][~h_glob_ok]).max()) != 0.0:
                issues.append("non-zero normalized_hand_global where masked invalid")

    return {"valid": len(issues) == 0, "issues": issues}


def generate_comparison_plots(
    output_dir: Path,
    per_video_arrays: dict[str, dict[str, np.ndarray]],
    agg: dict[str, np.ndarray],
) -> list[str]:
    """Generate raw-vs-normalized comparison plots for representative videos & overall."""
    saved: list[str] = []

    # 1. Representative video trajectories: raw wrist y vs shoulder-normalized wrist y, plus hand local scale.
    rep_ids = [aid for aid in ("AYA000264", "AYA000001") if aid in per_video_arrays]
    if not rep_ids:
        rep_ids = sorted(per_video_arrays)[:2]

    fig, axes = plt.subplots(len(rep_ids), 2, figsize=(13, 4.2 * len(rep_ids)))
    if len(rep_ids) == 1:
        axes = np.asarray([axes])

    for row_idx, aid in enumerate(rep_ids):
        d = per_video_arrays[aid]
        t = np.arange(d["full_hand_raw"].shape[0])

        ax_raw = axes[row_idx, 0]
        ax_norm = axes[row_idx, 1]
        for slot, color, name in ((0, "#1f77b4", "Slot 0 (L pref)"), (1, "#ff7f0e", "Slot 1 (R pref)")):
            hm = d["full_hand_mask"][:, slot]
            gm = d["full_hand_global_valid"][:, slot]
            raw_y = np.where(hm, d["full_hand_raw"][:, slot, 0, 1], np.nan)
            norm_y = np.where(gm, d["full_hand_global"][:, slot, 1], np.nan)
            ax_raw.plot(t, raw_y, marker="o", markersize=2.5, color=color, label=name)
            ax_norm.plot(t, norm_y, marker="o", markersize=2.5, color=color, label=name)

        ax_raw.invert_yaxis()
        ax_raw.set_title(f"{aid}: Raw Image-Space Hand Wrist Y")
        ax_raw.set_xlabel("Frame")
        ax_raw.set_ylabel("Raw Y (image space)")
        ax_raw.legend(fontsize=8)

        ax_norm.invert_yaxis()
        ax_norm.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, label="Shoulder center")
        ax_norm.set_title(f"{aid}: Shoulder-Normalized Hand Wrist Y")
        ax_norm.set_xlabel("Frame")
        ax_norm.set_ylabel("Normalized Y (shoulder widths)")
        ax_norm.legend(fontsize=8)

    fig.tight_layout()
    p1 = output_dir / "representative_videos_raw_vs_normalized.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Distribution comparison: Raw vs Normalized Pose & Hands.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].hist(agg["raw_pose_xy"][:, 0], bins=50, alpha=0.55, density=True, label="Raw Pose X")
    axes[0, 0].hist(agg["raw_pose_xy"][:, 1], bins=50, alpha=0.55, density=True, label="Raw Pose Y")
    axes[0, 0].set_title("Raw Pose XY (Valid Upper Body 0-16)")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].hist(agg["norm_pose_xy"][:, 0], bins=50, alpha=0.55, density=True, label="Norm Pose X")
    axes[0, 1].hist(agg["norm_pose_xy"][:, 1], bins=50, alpha=0.55, density=True, label="Norm Pose Y")
    axes[0, 1].set_title("Shoulder-Normalized Pose XY")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].hist(agg["raw_hand_xyz"][:, :, 0].ravel(), bins=50, alpha=0.55, density=True, label="Raw Hand X")
    axes[1, 0].hist(agg["raw_hand_xyz"][:, :, 1].ravel(), bins=50, alpha=0.55, density=True, label="Raw Hand Y")
    axes[1, 0].set_title("Raw Hand XY (Valid Detections)")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].hist(agg["norm_hand_local"][:, :, 0].ravel(), bins=50, alpha=0.55, density=True, label="Local Hand X")
    axes[1, 1].hist(agg["norm_hand_local"][:, :, 1].ravel(), bins=50, alpha=0.55, density=True, label="Local Hand Y")
    axes[1, 1].hist(agg["norm_hand_local"][:, :, 2].ravel(), bins=50, alpha=0.45, density=True, label="Local Hand Z")
    axes[1, 1].set_title("Wrist-Centered & Palm-Scaled Hand XYZ")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    p2 = output_dir / "raw_vs_normalized_distributions.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Hand skeleton shape comparison (raw vs local normalized) on representative frame.
    if "AYA000264" in per_video_arrays:
        d = per_video_arrays["AYA000264"]
        valid_frames = np.where(d["full_hand_local_valid"][:, 0])[0]
        if valid_frames.size > 0:
            f_idx = int(valid_frames[len(valid_frames) // 2])
            raw_h = d["full_hand_raw"][f_idx, 0]
            loc_h = d["full_hand_local"][f_idx, 0]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
            axes[0].scatter(raw_h[:, 0], raw_h[:, 1], c="tab:blue")
            axes[0].invert_yaxis()
            axes[0].set_title(f"AYA000264 Frame {f_idx} Slot 0: Raw Hand XY")
            axes[0].set_aspect("equal", adjustable="datalim")

            axes[1].scatter(loc_h[:, 0], loc_h[:, 1], c="tab:green")
            axes[1].scatter([0.0], [0.0], c="red", marker="x", s=80, label="Wrist (0,0)")
            axes[1].invert_yaxis()
            axes[1].set_title(f"AYA000264 Frame {f_idx} Slot 0: Local Normalized Hand XY")
            axes[1].set_aspect("equal", adjustable="datalim")
            axes[1].legend(fontsize=8)
            fig.tight_layout()
            p3 = output_dir / "representative_hand_local_skeleton.png"
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            saved.append(str(p3))

    return saved


def format_text_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "LANDMARK NORMALIZATION PILOT REPORT",
        "=" * 60,
        f"Input directory  : {report['input_dir']}",
        f"Output directory : {report['output_dir']}",
        f"Videos processed : {s['videos_processed']} (all valid: {s['all_outputs_valid']})",
        f"Total frames     : {s['total_frames']}",
        f"Total NPZ bytes  : {s['total_output_npz_bytes']}",
        "",
        "1. AVAILABILITY & MISSINGNESS",
        f"  Shoulder normalization unavailable frames : {s['shoulder_unavailable_frames']} / {s['total_frames']}",
        f"  Detected hand slots                       : {s['total_detected_hand_slots']} / {s['total_hand_slots']}",
        f"  Undetected hand slots (masked)            : {s['total_undetected_hand_slots']} / {s['total_hand_slots']}",
        f"  Hand-local unavail (among detected)       : {s['hand_local_unavailable_among_detected']}",
        f"  Hand-local unavail (total slots)          : {s['hand_local_unavailable_total_slots']} / {s['total_hand_slots']}",
        f"  Hand-global valid slots                   : {s['total_hand_global_valid_slots']} / {s['total_hand_slots']}",
        "",
        "2. RAW VS NORMALIZED DISTRIBUTIONS",
    ]
    for group_name, stats in report["distributions"].items():
        lines.append(f"  {group_name}: {stats}")

    tc = report["temporal_continuity"]
    lines.extend([
        "",
        "3. TEMPORAL DIFFERENCES (VALID FRAMES ONLY, NO SMOOTHING)",
        f"  Normalized hand-local step dist  : {tc['hand_local_step_distribution']}",
        f"  Normalized hand-global step dist : {tc['hand_global_step_distribution']}",
        f"  Normalized pose wrist step dist  : {tc['pose_wrist_step_distribution']}",
        f"  Total abrupt movement flags      : {tc['total_abrupt_flags']}",
        "",
        "4. GENERATED PLOTS",
    ])
    for p in report["plots"]:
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

    npz_paths = sorted(input_dir.glob("*.npz"))
    if not npz_paths:
        raise FileNotFoundError(f"No .npz files found in {input_dir}")

    records: list[dict[str, Any]] = []
    per_video_arrays: dict[str, dict[str, np.ndarray]] = {}
    agg_lists: dict[str, list[np.ndarray]] = {
        "raw_pose_xy": [],
        "raw_pose_z": [],
        "norm_pose_xy": [],
        "norm_pose_z": [],
        "raw_hand_xyz": [],
        "norm_hand_local": [],
        "norm_hand_global": [],
        "local_steps": [],
        "global_steps": [],
        "pose_wrist_steps": [],
    }
    all_abrupt_flags: list[dict[str, Any]] = []

    for npz_path in npz_paths:
        rec, arrs = normalize_single_npz(npz_path, output_dir)
        records.append(rec)
        all_abrupt_flags.extend(rec["abrupt_flags"])
        if rec["asset_id"] in ("AYA000264", "AYA000001"):
            per_video_arrays[rec["asset_id"]] = arrs
        for key in agg_lists:
            if arrs[key].size > 0:
                agg_lists[key].append(arrs[key])

    agg = {
        k: np.concatenate(v, axis=0) if v else np.empty((0,), dtype=np.float32)
        for k, v in agg_lists.items()
    }
    plot_paths = generate_comparison_plots(output_dir, per_video_arrays, agg)

    total_frames = sum(r["frames"] for r in records)
    total_hand_slots = total_frames * 2
    summary = {
        "videos_processed": len(records),
        "all_outputs_valid": all(r["validation"]["valid"] for r in records),
        "total_frames": total_frames,
        "total_hand_slots": total_hand_slots,
        "total_output_npz_bytes": sum(r["npz_size_bytes"] for r in records),
        "shoulder_unavailable_frames": sum(r["shoulder_unavailable_frames"] for r in records),
        "total_detected_hand_slots": sum(r["detected_hand_slots"] for r in records),
        "total_undetected_hand_slots": sum(r["undetected_hand_slots"] for r in records),
        "hand_local_unavailable_among_detected": sum(
            r["hand_local_unavailable_among_detected"] for r in records
        ),
        "hand_local_unavailable_total_slots": sum(
            r["hand_local_unavailable_total_slots"] for r in records
        ),
        "total_hand_global_valid_slots": sum(r["hand_global_valid_slots"] for r in records),
    }

    distributions = {
        "raw_pose_x": _describe(agg["raw_pose_xy"][:, 0]) if agg["raw_pose_xy"].size else {},
        "raw_pose_y": _describe(agg["raw_pose_xy"][:, 1]) if agg["raw_pose_xy"].size else {},
        "raw_pose_z": _describe(agg["raw_pose_z"]) if agg["raw_pose_z"].size else {},
        "normalized_pose_x": _describe(agg["norm_pose_xy"][:, 0]) if agg["norm_pose_xy"].size else {},
        "normalized_pose_y": _describe(agg["norm_pose_xy"][:, 1]) if agg["norm_pose_xy"].size else {},
        "normalized_pose_z": _describe(agg["norm_pose_z"]) if agg["norm_pose_z"].size else {},
        "raw_hand_x": _describe(agg["raw_hand_xyz"][:, :, 0].ravel()) if agg["raw_hand_xyz"].size else {},
        "raw_hand_y": _describe(agg["raw_hand_xyz"][:, :, 1].ravel()) if agg["raw_hand_xyz"].size else {},
        "raw_hand_z": _describe(agg["raw_hand_xyz"][:, :, 2].ravel()) if agg["raw_hand_xyz"].size else {},
        "normalized_hand_local_x": _describe(agg["norm_hand_local"][:, :, 0].ravel()) if agg["norm_hand_local"].size else {},
        "normalized_hand_local_y": _describe(agg["norm_hand_local"][:, :, 1].ravel()) if agg["norm_hand_local"].size else {},
        "normalized_hand_local_z": _describe(agg["norm_hand_local"][:, :, 2].ravel()) if agg["norm_hand_local"].size else {},
        "normalized_hand_global_x": _describe(agg["norm_hand_global"][:, 0]) if agg["norm_hand_global"].size else {},
        "normalized_hand_global_y": _describe(agg["norm_hand_global"][:, 1]) if agg["norm_hand_global"].size else {},
    }

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "validity_mask_columns": VALIDITY_MASK_COLUMNS,
        "summary": summary,
        "distributions": distributions,
        "temporal_continuity": {
            "thresholds": {
                "hand_local_jump": ABRUPT_LOCAL_JUMP_THRESHOLD,
                "hand_global_jump": ABRUPT_GLOBAL_JUMP_THRESHOLD,
                "pose_wrist_jump": ABRUPT_POSE_JUMP_THRESHOLD,
            },
            "hand_local_step_distribution": _describe(agg["local_steps"]),
            "hand_global_step_distribution": _describe(agg["global_steps"]),
            "pose_wrist_step_distribution": _describe(agg["pose_wrist_steps"]),
            "total_abrupt_flags": len(all_abrupt_flags),
            "top_abrupt_flags": sorted(
                all_abrupt_flags, key=lambda x: x["step_magnitude"], reverse=True
            )[:20],
        },
        "plots": plot_paths,
        "videos": [
            {k: v for k, v in r.items() if k != "abrupt_flags"}
            for r in records
        ],
    }

    json_path = output_dir / "normalization_report.json"
    txt_path = output_dir / "normalization_report.txt"
    txt_text = format_text_report(report)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    txt_path.write_text(txt_text, encoding="utf-8")

    print(txt_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved text report: {txt_path}")
    return 0 if summary["all_outputs_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
