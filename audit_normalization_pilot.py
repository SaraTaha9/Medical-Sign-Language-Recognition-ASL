#!/usr/bin/env python3
"""Independent mathematical audit of pilot landmark normalization invariants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import OUTPUT_ROOT

DEFAULT_NORM_DIR = OUTPUT_ROOT / "normalized_landmark_pilot"
DEFAULT_RAW_DIR = OUTPUT_ROOT / "landmark_pilot"
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "normalization_audit"

INVARIANT_TOL = 1e-5
MIN_SCALE_EPS = 1e-6
ABRUPT_GLOBAL_THRESHOLD = 0.35
ABRUPT_LOCAL_THRESHOLD = 0.50


def _scalar_str(arr: np.ndarray) -> str:
    return str(arr.item()) if arr.ndim == 0 else str(arr)


def _stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "count": int(values.size),
        "min": round(float(np.min(values)), 8),
        "max": round(float(np.max(values)), 8),
        "mean": round(float(np.mean(values)), 8),
        "std": round(float(np.std(values)), 8),
    }


def _find_missing_separated_pairs(
    frame_indices: np.ndarray, valid_mask: np.ndarray
) -> list[tuple[int, int, int]]:
    """Return (idx_prev, idx_curr, frame_gap) where valid frames are separated by missing ones."""
    valid_positions = np.where(valid_mask)[0]
    pairs: list[tuple[int, int, int]] = []
    for k in range(len(valid_positions) - 1):
        i1 = int(valid_positions[k])
        i2 = int(valid_positions[k + 1])
        gap = int(frame_indices[i2] - frame_indices[i1])
        if gap > 1:
            pairs.append((i1, i2, gap))
    return pairs


def audit_video(norm_path: Path, raw_path: Path) -> dict[str, Any]:
    """Verify every mathematical invariant for a single normalized vs raw NPZ pair."""
    with np.load(norm_path, allow_pickle=False) as norm, np.load(raw_path, allow_pickle=False) as raw:
        asset_id = _scalar_str(norm["asset_id"])
        label = _scalar_str(norm["canonical_label"])

        frame_idx = norm["frame_indices"]
        raw_frame_idx = raw["frame_indices"]
        frame_idx_match = bool(np.array_equal(frame_idx, raw_frame_idx))
        non_consecutive_frame_idx = int((np.diff(frame_idx) != 1).sum())

        vm = norm["normalization_validity_masks"]
        sh_valid = vm[:, 0]
        h_loc_valid = vm[:, 1:3]
        h_glob_valid = vm[:, 3:5]

        # --- 1. Hand-local invariants ---
        raw_hands = raw["hand_landmarks"].astype(np.float64)
        raw_hand_mask = raw["hand_mask"].astype(np.bool_)
        norm_hand_local = norm["normalized_hand_local"].astype(np.float64)
        saved_hand_scale = norm["hand_scale"].astype(np.float64)
        handedness = norm["hand_handedness"]

        wrist_err_vals: list[float] = []
        palm_len_err_vals: list[float] = []
        scale_recompute_err_vals: list[float] = []
        hand_scales: list[float] = []

        for t in range(len(frame_idx)):
            for slot in (0, 1):
                if not h_loc_valid[t, slot]:
                    continue
                wrist = norm_hand_local[t, slot, 0, :]
                mid_mcp = norm_hand_local[t, slot, 9, :]
                wrist_err_vals.append(float(np.max(np.abs(wrist))))
                palm_len = float(np.linalg.norm(mid_mcp - wrist))
                palm_len_err_vals.append(abs(palm_len - 1.0))

                raw_scale = float(np.linalg.norm(raw_hands[t, slot, 9, :] - raw_hands[t, slot, 0, :]))
                hand_scales.append(raw_scale)
                scale_recompute_err_vals.append(abs(raw_scale - saved_hand_scale[t, slot]))

        invalid_hand_local_nonzero = (
            float(np.max(np.abs(norm_hand_local[~h_loc_valid])))
            if (~h_loc_valid).any()
            else 0.0
        )

        # --- 2. Shoulder normalization invariants ---
        raw_pose = raw["pose_landmarks"][:, :17, :].astype(np.float64)
        raw_pose_mask = raw["pose_landmark_mask"][:, :17].astype(np.bool_)
        norm_pose_xy = norm["normalized_pose_xy"].astype(np.float64)
        norm_pose_z = norm["normalized_pose_z"].astype(np.float64)
        saved_sh_center = norm["shoulder_center"].astype(np.float64)
        saved_sh_width = norm["shoulder_width"].astype(np.float64)

        recomp_sh_valid = raw_pose_mask[:, 11] & raw_pose_mask[:, 12]
        raw_sh_center = 0.5 * (raw_pose[:, 11, :2] + raw_pose[:, 12, :2])
        raw_sh_width = np.linalg.norm(raw_pose[:, 11, :2] - raw_pose[:, 12, :2], axis=-1)
        recomp_sh_valid = recomp_sh_valid & (raw_sh_width > MIN_SCALE_EPS)

        sh_mask_exact = bool(np.array_equal(sh_valid, recomp_sh_valid))
        sh_center_norm_err: list[float] = []
        sh_width_norm_err: list[float] = []
        sh_center_recomp_err: list[float] = []
        sh_width_recomp_err: list[float] = []

        for t in np.where(sh_valid)[0]:
            norm_center = 0.5 * (norm_pose_xy[t, 11, :] + norm_pose_xy[t, 12, :])
            norm_width = float(np.linalg.norm(norm_pose_xy[t, 11, :] - norm_pose_xy[t, 12, :]))
            sh_center_norm_err.append(float(np.max(np.abs(norm_center))))
            sh_width_norm_err.append(abs(norm_width - 1.0))
            sh_center_recomp_err.append(float(np.max(np.abs(saved_sh_center[t] - raw_sh_center[t]))))
            sh_width_recomp_err.append(abs(float(saved_sh_width[t] - raw_sh_width[t])))

        pose_valid = sh_valid[:, None] & raw_pose_mask
        invalid_pose_xy_nonzero = (
            float(np.max(np.abs(norm_pose_xy[~pose_valid])))
            if (~pose_valid).any()
            else 0.0
        )
        invalid_pose_z_nonzero = (
            float(np.max(np.abs(norm_pose_z[~pose_valid])))
            if (~pose_valid).any()
            else 0.0
        )

        # --- 3. Hand-global independent recomputation ---
        norm_hand_global = norm["normalized_hand_global"].astype(np.float64)
        recomp_glob_valid = raw_hand_mask & sh_valid[:, None]
        glob_mask_exact = bool(np.array_equal(h_glob_valid, recomp_glob_valid))

        glob_abs_errs: list[float] = []
        for t in range(len(frame_idx)):
            for slot in (0, 1):
                if not recomp_glob_valid[t, slot]:
                    continue
                recomp_xy = (raw_hands[t, slot, 0, :2] - raw_sh_center[t]) / raw_sh_width[t]
                diff = np.abs(norm_hand_global[t, slot, :] - recomp_xy)
                glob_abs_errs.extend(diff.tolist())

        invalid_hand_global_nonzero = (
            float(np.max(np.abs(norm_hand_global[~h_glob_valid])))
            if (~h_glob_valid).any()
            else 0.0
        )

        # --- 4. Temporal continuity (strict frame_indices diff == 1 vs missing-separated) ---
        consec_global_steps: list[float] = []
        consec_local_steps: list[float] = []
        gap_global_steps: list[float] = []
        gap_local_steps: list[float] = []
        abrupt_events: list[dict[str, Any]] = []

        for slot in (0, 1):
            other = 1 - slot
            for t in range(len(frame_idx) - 1):
                if int(frame_idx[t + 1] - frame_idx[t]) != 1:
                    continue
                if h_glob_valid[t, slot] and h_glob_valid[t + 1, slot]:
                    g_step = float(np.linalg.norm(norm_hand_global[t + 1, slot] - norm_hand_global[t, slot]))
                    consec_global_steps.append(g_step)
                    if g_step > ABRUPT_GLOBAL_THRESHOLD:
                        lbl_prev = str(handedness[t, slot])
                        lbl_curr = str(handedness[t + 1, slot])
                        handedness_changed = lbl_prev != lbl_curr
                        closer_to_other_slot = False
                        cross_dist = None
                        if h_glob_valid[t, other]:
                            cross_dist = float(np.linalg.norm(norm_hand_global[t + 1, slot] - norm_hand_global[t, other]))
                            closer_to_other_slot = cross_dist < g_step
                        abrupt_events.append({
                            "asset_id": asset_id,
                            "canonical_label": label,
                            "metric": "hand_global",
                            "slot": slot,
                            "frame_from": int(frame_idx[t]),
                            "frame_to": int(frame_idx[t + 1]),
                            "step": round(g_step, 4),
                            "handedness_from": lbl_prev,
                            "handedness_to": lbl_curr,
                            "handedness_changed": handedness_changed,
                            "cross_slot_dist": round(cross_dist, 4) if cross_dist is not None else None,
                            "closer_to_other_slot": closer_to_other_slot,
                        })

                if h_loc_valid[t, slot] and h_loc_valid[t + 1, slot]:
                    l_step = float(
                        np.linalg.norm(norm_hand_local[t + 1, slot] - norm_hand_local[t, slot], axis=-1).mean()
                    )
                    consec_local_steps.append(l_step)
                    if l_step > ABRUPT_LOCAL_THRESHOLD:
                        lbl_prev = str(handedness[t, slot])
                        lbl_curr = str(handedness[t + 1, slot])
                        handedness_changed = lbl_prev != lbl_curr
                        closer_to_other_slot = False
                        cross_dist = None
                        if h_loc_valid[t, other]:
                            cross_dist = float(
                                np.linalg.norm(
                                    norm_hand_local[t + 1, slot] - norm_hand_local[t, other], axis=-1
                                ).mean()
                            )
                            closer_to_other_slot = cross_dist < l_step
                        abrupt_events.append({
                            "asset_id": asset_id,
                            "canonical_label": label,
                            "metric": "hand_local",
                            "slot": slot,
                            "frame_from": int(frame_idx[t]),
                            "frame_to": int(frame_idx[t + 1]),
                            "step": round(l_step, 4),
                            "handedness_from": lbl_prev,
                            "handedness_to": lbl_curr,
                            "handedness_changed": handedness_changed,
                            "cross_slot_dist": round(cross_dist, 4) if cross_dist is not None else None,
                            "closer_to_other_slot": closer_to_other_slot,
                        })

            # Valid observations separated by missing frames (gap > 1)
            for i1, i2, _ in _find_missing_separated_pairs(frame_idx, h_glob_valid[:, slot]):
                gap_global_steps.append(
                    float(np.linalg.norm(norm_hand_global[i2, slot] - norm_hand_global[i1, slot]))
                )
            for i1, i2, _ in _find_missing_separated_pairs(frame_idx, h_loc_valid[:, slot]):
                gap_local_steps.append(
                    float(np.linalg.norm(norm_hand_local[i2, slot] - norm_hand_local[i1, slot], axis=-1).mean())
                )

        # --- 5. Pose depth z verification ---
        raw_sh_z_mid = 0.5 * (raw_pose[:, 11, 2] + raw_pose[:, 12, 2])
        pose_z_recomp_errs: list[float] = []
        pose_z_shoulder_mid_errs: list[float] = []
        for t in np.where(sh_valid)[0]:
            pose_z_shoulder_mid_errs.append(abs(0.5 * float(norm_pose_z[t, 11] + norm_pose_z[t, 12])))
            valid_j = raw_pose_mask[t]
            recomp_z = (raw_pose[t, valid_j, 2] - raw_sh_z_mid[t]) / raw_sh_width[t]
            pose_z_recomp_errs.extend(np.abs(norm_pose_z[t, valid_j] - recomp_z).tolist())

        valid_pose_z_vals = norm_pose_z[pose_valid]

    return {
        "asset_id": asset_id,
        "canonical_label": label,
        "frames": int(len(frame_idx)),
        "frame_idx_match_raw": frame_idx_match,
        "non_consecutive_frame_idx_transitions": non_consecutive_frame_idx,
        "hand_local": {
            "wrist_max_abs_err": max(wrist_err_vals, default=0.0),
            "palm_len_max_err_from_1": max(palm_len_err_vals, default=0.0),
            "scale_recomp_max_err": max(scale_recompute_err_vals, default=0.0),
            "invalid_nonzero_max": invalid_hand_local_nonzero,
            "hand_scale_stats": _stats(np.asarray(hand_scales, dtype=np.float64)),
        },
        "shoulder_norm": {
            "mask_exact_match": sh_mask_exact,
            "shoulder_center_max_abs_err": max(sh_center_norm_err, default=0.0),
            "shoulder_width_max_err_from_1": max(sh_width_norm_err, default=0.0),
            "shoulder_center_recomp_max_err": max(sh_center_recomp_err, default=0.0),
            "shoulder_width_recomp_max_err": max(sh_width_recomp_err, default=0.0),
            "invalid_pose_xy_nonzero_max": invalid_pose_xy_nonzero,
            "shoulder_width_stats": _stats(raw_sh_width[sh_valid]),
        },
        "hand_global": {
            "mask_exact_match": glob_mask_exact,
            "recomp_max_abs_err": max(glob_abs_errs, default=0.0),
            "recomp_mean_abs_err": float(np.mean(glob_abs_errs)) if glob_abs_errs else 0.0,
            "invalid_nonzero_max": invalid_hand_global_nonzero,
        },
        "temporal_continuity": {
            "consec_global_steps": consec_global_steps,
            "consec_local_steps": consec_local_steps,
            "gap_global_steps": gap_global_steps,
            "gap_local_steps": gap_local_steps,
            "abrupt_events": abrupt_events,
        },
        "pose_depth": {
            "recomp_max_abs_err": max(pose_z_recomp_errs, default=0.0),
            "recomp_mean_abs_err": float(np.mean(pose_z_recomp_errs)) if pose_z_recomp_errs else 0.0,
            "shoulder_z_mid_max_abs_err": max(pose_z_shoulder_mid_errs, default=0.0),
            "invalid_pose_z_nonzero_max": invalid_pose_z_nonzero,
            "pose_z_stats": _stats(valid_pose_z_vals),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm-dir", type=Path, default=DEFAULT_NORM_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    norm_dir = args.norm_dir.resolve()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    norm_files = sorted(norm_dir.glob("*.npz"))
    if not norm_files:
        raise FileNotFoundError(f"No NPZ files found in {norm_dir}")

    per_video: list[dict[str, Any]] = []
    all_consec_global: list[float] = []
    all_consec_local: list[float] = []
    all_gap_global: list[float] = []
    all_gap_local: list[float] = []
    all_abrupt: list[dict[str, Any]] = []
    all_hand_scales: list[dict[str, Any]] = []
    all_pose_z_stats: list[dict[str, Any]] = []

    for norm_path in norm_files:
        raw_path = raw_dir / norm_path.name
        if not raw_path.is_file():
            raise FileNotFoundError(f"Matching raw NPZ not found: {raw_path}")
        res = audit_video(norm_path, raw_path)
        per_video.append(res)

        tc = res["temporal_continuity"]
        all_consec_global.extend(tc["consec_global_steps"])
        all_consec_local.extend(tc["consec_local_steps"])
        all_gap_global.extend(tc["gap_global_steps"])
        all_gap_local.extend(tc["gap_local_steps"])
        all_abrupt.extend(tc["abrupt_events"])
        all_hand_scales.append({"asset_id": res["asset_id"], **res["hand_local"]["hand_scale_stats"]})
        all_pose_z_stats.append({"asset_id": res["asset_id"], **res["pose_depth"]["pose_z_stats"]})

    # Aggregate invariant checks.
    failed_invariants: list[str] = []

    max_wrist_err = max(v["hand_local"]["wrist_max_abs_err"] for v in per_video)
    max_palm_err = max(v["hand_local"]["palm_len_max_err_from_1"] for v in per_video)
    max_hscale_err = max(v["hand_local"]["scale_recomp_max_err"] for v in per_video)
    max_hloc_inv_nz = max(v["hand_local"]["invalid_nonzero_max"] for v in per_video)
    if max_wrist_err > INVARIANT_TOL:
        failed_invariants.append(f"Hand wrist not at (0,0,0): max_abs_err={max_wrist_err}")
    if max_palm_err > INVARIANT_TOL:
        failed_invariants.append(f"Hand ||p9 - p0|| != 1: max_err={max_palm_err}")
    if max_hloc_inv_nz > 0.0:
        failed_invariants.append(f"Non-zero invalid hand_local entries: {max_hloc_inv_nz}")

    sh_masks_ok = all(v["shoulder_norm"]["mask_exact_match"] for v in per_video)
    max_sh_center_err = max(v["shoulder_norm"]["shoulder_center_max_abs_err"] for v in per_video)
    max_sh_width_err = max(v["shoulder_norm"]["shoulder_width_max_err_from_1"] for v in per_video)
    max_pose_inv_nz = max(v["shoulder_norm"]["invalid_pose_xy_nonzero_max"] for v in per_video)
    if not sh_masks_ok:
        failed_invariants.append("Shoulder validity mask mismatch vs raw Pose mask")
    if max_sh_center_err > INVARIANT_TOL:
        failed_invariants.append(f"Normalized shoulder center != (0,0): max_abs_err={max_sh_center_err}")
    if max_sh_width_err > INVARIANT_TOL:
        failed_invariants.append(f"Normalized shoulder width != 1: max_err={max_sh_width_err}")
    if max_pose_inv_nz > 0.0:
        failed_invariants.append(f"Non-zero invalid pose_xy entries: {max_pose_inv_nz}")

    glob_masks_ok = all(v["hand_global"]["mask_exact_match"] for v in per_video)
    max_glob_err = max(v["hand_global"]["recomp_max_abs_err"] for v in per_video)
    mean_glob_err = float(np.mean([v["hand_global"]["recomp_mean_abs_err"] for v in per_video]))
    max_hglob_inv_nz = max(v["hand_global"]["invalid_nonzero_max"] for v in per_video)
    if not glob_masks_ok:
        failed_invariants.append("Hand-global validity mask mismatch vs raw masks")
    if max_glob_err > INVARIANT_TOL:
        failed_invariants.append(f"Hand-global recomputation mismatch: max_abs_err={max_glob_err}")
    if max_hglob_inv_nz > 0.0:
        failed_invariants.append(f"Non-zero invalid hand_global entries: {max_hglob_inv_nz}")

    max_posez_err = max(v["pose_depth"]["recomp_max_abs_err"] for v in per_video)
    mean_posez_err = float(np.mean([v["pose_depth"]["recomp_mean_abs_err"] for v in per_video]))
    max_posez_sh_err = max(v["pose_depth"]["shoulder_z_mid_max_abs_err"] for v in per_video)
    max_posez_inv_nz = max(v["pose_depth"]["invalid_pose_z_nonzero_max"] for v in per_video)
    if max_posez_err > INVARIANT_TOL:
        failed_invariants.append(f"Pose z recomputation mismatch: max_abs_err={max_posez_err}")
    if max_posez_sh_err > INVARIANT_TOL:
        failed_invariants.append(f"Pose z shoulder midpoint != 0: max_abs_err={max_posez_sh_err}")
    if max_posez_inv_nz > 0.0:
        failed_invariants.append(f"Non-zero invalid pose_z entries: {max_posez_inv_nz}")

    # Hand scale & pose depth cross-video consistency summary
    scale_means = np.asarray([s["mean"] for s in all_hand_scales], dtype=np.float64)
    scale_stds = np.asarray([s["std"] for s in all_hand_scales], dtype=np.float64)
    posez_stds = np.asarray([p["std"] for p in all_pose_z_stats], dtype=np.float64)

    abrupt_global = [e for e in all_abrupt if e["metric"] == "hand_global"]
    abrupt_local = [e for e in all_abrupt if e["metric"] == "hand_local"]
    abrupt_explained_by_slot = [
        e for e in all_abrupt if e["handedness_changed"] or e["closer_to_other_slot"]
    ]

    summary = {
        "videos_audited": len(per_video),
        "all_frame_indices_match_raw": all(v["frame_idx_match_raw"] for v in per_video),
        "non_consecutive_frame_index_transitions": sum(
            v["non_consecutive_frame_idx_transitions"] for v in per_video
        ),
        "failed_invariants": failed_invariants,
        "invariants": {
            "1_hand_local": {
                "wrist_max_abs_err": max_wrist_err,
                "palm_len_max_err_from_1": max_palm_err,
                "scale_recomp_max_err": max_hscale_err,
                "invalid_nonzero_max": max_hloc_inv_nz,
                "per_video_hand_scale_mean_range": [round(float(scale_means.min()), 4), round(float(scale_means.max()), 4)],
                "per_video_hand_scale_std_range": [round(float(scale_stds.min()), 4), round(float(scale_stds.max()), 4)],
            },
            "2_shoulder_normalization": {
                "mask_exact_match_all": sh_masks_ok,
                "shoulder_center_max_abs_err": max_sh_center_err,
                "shoulder_width_max_err_from_1": max_sh_width_err,
                "invalid_pose_xy_nonzero_max": max_pose_inv_nz,
            },
            "3_hand_global": {
                "mask_exact_match_all": glob_masks_ok,
                "recomp_max_abs_err": max_glob_err,
                "recomp_mean_abs_err": mean_glob_err,
                "invalid_nonzero_max": max_hglob_inv_nz,
            },
            "4_temporal_continuity": {
                "consecutive_valid_hand_global_steps": _stats(np.asarray(all_consec_global, dtype=np.float64)),
                "missing_separated_hand_global_steps": _stats(np.asarray(all_gap_global, dtype=np.float64)),
                "consecutive_valid_hand_local_steps": _stats(np.asarray(all_consec_local, dtype=np.float64)),
                "missing_separated_hand_local_steps": _stats(np.asarray(all_gap_local, dtype=np.float64)),
                "abrupt_global_events_count": len(abrupt_global),
                "abrupt_local_events_count": len(abrupt_local),
                "abrupt_events_explained_by_slot_or_handedness_change": len(abrupt_explained_by_slot),
                "abrupt_events": sorted(all_abrupt, key=lambda x: x["step"], reverse=True)[:25],
            },
            "5_pose_depth": {
                "formula": "(raw_pose_z - 0.5 * (raw_pose_z[11] + raw_pose_z[12])) / shoulder_width_2d",
                "recomp_max_abs_err": max_posez_err,
                "recomp_mean_abs_err": mean_posez_err,
                "shoulder_z_mid_max_abs_err": max_posez_sh_err,
                "invalid_pose_z_nonzero_max": max_posez_inv_nz,
                "per_video_pose_z_std_range": [round(float(posez_stds.min()), 4), round(float(posez_stds.max()), 4)],
            },
        },
        "per_video_hand_scales": all_hand_scales,
        "per_video_pose_depth_stats": all_pose_z_stats,
        "videos": [
            {k: v for k, v in r.items() if k != "temporal_continuity"}
            for r in per_video
        ],
    }

    lines = [
        "MATHEMATICAL NORMALIZATION AUDIT REPORT",
        "=" * 60,
        f"Videos audited            : {summary['videos_audited']}",
        f"Frame indices match raw   : {summary['all_frame_indices_match_raw']}",
        f"Non-consec frame_indices  : {summary['non_consecutive_frame_index_transitions']}",
        f"Failed invariants         : {len(failed_invariants)} -> {failed_invariants}",
        "",
        "1. HAND-LOCAL INVARIANTS",
        f"  Wrist (lm 0) max abs err from (0,0,0) : {max_wrist_err:.3e}",
        f"  Palm ||lm9 - lm0|| max err from 1.0   : {max_palm_err:.3e}",
        f"  Hand scale recomputation max err      : {max_hscale_err:.3e}",
        f"  Invalid masked-slot nonzero max       : {max_hloc_inv_nz:.3e}",
        f"  Per-video hand_scale mean range       : {summary['invariants']['1_hand_local']['per_video_hand_scale_mean_range']}",
        "",
        "2. SHOULDER NORMALIZATION INVARIANTS",
        f"  Mask exact match                      : {sh_masks_ok}",
        f"  Shoulder center max abs err from (0,0): {max_sh_center_err:.3e}",
        f"  Shoulder width max err from 1.0       : {max_sh_width_err:.3e}",
        f"  Invalid pose_xy nonzero max           : {max_pose_inv_nz:.3e}",
        "",
        "3. HAND-GLOBAL INVARIANTS",
        f"  Mask exact match                      : {glob_masks_ok}",
        f"  Recomputation max abs err             : {max_glob_err:.3e}",
        f"  Recomputation mean abs err            : {mean_glob_err:.3e}",
        f"  Invalid masked-slot nonzero max       : {max_hglob_inv_nz:.3e}",
        "",
        "4. TEMPORAL CONTINUITY (frame_indices diff == 1 vs missing-gap separated)",
        f"  Consecutive hand-global steps : {summary['invariants']['4_temporal_continuity']['consecutive_valid_hand_global_steps']}",
        f"  Gap-separated hand-global     : {summary['invariants']['4_temporal_continuity']['missing_separated_hand_global_steps']}",
        f"  Consecutive hand-local steps  : {summary['invariants']['4_temporal_continuity']['consecutive_valid_hand_local_steps']}",
        f"  Gap-separated hand-local      : {summary['invariants']['4_temporal_continuity']['missing_separated_hand_local_steps']}",
        f"  Abrupt global (>0.35) / local (>0.50) : {len(abrupt_global)} / {len(abrupt_local)}",
        f"  Explained by slot/handedness change   : {len(abrupt_explained_by_slot)} / {len(all_abrupt)}",
        "",
        "5. POSE DEPTH INVARIANTS",
        f"  Formula                       : {summary['invariants']['5_pose_depth']['formula']}",
        f"  Recomputation max abs err     : {max_posez_err:.3e}",
        f"  Recomputation mean abs err    : {mean_posez_err:.3e}",
        f"  Shoulder z-mid max abs err    : {max_posez_sh_err:.3e}",
        f"  Invalid pose_z nonzero max    : {max_posez_inv_nz:.3e}",
        f"  Per-video pose_z std range    : {summary['invariants']['5_pose_depth']['per_video_pose_z_std_range']}",
    ]

    txt_text = "\n".join(lines) + "\n"
    json_path = output_dir / "normalization_audit.json"
    txt_path = output_dir / "normalization_audit.txt"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    txt_path.write_text(txt_text, encoding="utf-8")

    print(txt_text)
    print(f"Saved JSON audit: {json_path}")
    print(f"Saved text audit: {txt_path}")
    return 0 if not failed_invariants else 1


if __name__ == "__main__":
    raise SystemExit(main())
