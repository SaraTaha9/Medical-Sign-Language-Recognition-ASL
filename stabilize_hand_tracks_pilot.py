#!/usr/bin/env python3
"""Conservative temporal hand-identity stabilization experiment on 20 pilot videos."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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

DEFAULT_NORM_DIR = OUTPUT_ROOT / "normalized_landmark_pilot"
DEFAULT_RAW_DIR = OUTPUT_ROOT / "landmark_pilot"
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "hand_tracking_pilot"

MAX_DISPLACEMENT = 0.65       # max normalized wrist displacement (shoulder widths) per step
AMBIGUITY_MARGIN = 0.08       # min cost gap between best and second-best assignment
HANDEDNESS_SOFT_PENALTY = 0.06  # soft cue penalty when handedness mismatches track history
MAX_GAP_FRAMES = 3            # max missing/unassigned frame gap allowed before breaking track
ABRUPT_GLOBAL_THRESHOLD = 0.35

PLOT_TARGET_IDS = ("AYA000116", "AYA000001", "AYA000264")


def _scalar_str(arr: np.ndarray) -> str:
    return str(arr.item()) if arr.ndim == 0 else str(arr)


def _handedness_penalty(
    track_hist: Counter[str], obs_label: str, obs_score: float, soft_weight: float
) -> float:
    """Soft handedness penalty based on prior track handedness counts (never hard-blocks)."""
    if not track_hist or not obs_label:
        return 0.0
    dominant_label, dom_count = track_hist.most_common(1)[0]
    total = sum(track_hist.values())
    if total == 0 or dom_count / total < 0.6:
        return 0.0
    if obs_label != dominant_label:
        return soft_weight * min(max(obs_score, 0.0), 1.0)
    return 0.0


def _analyze_original_events(
    frame_indices: np.ndarray,
    hand_mask: np.ndarray,
    hand_global: np.ndarray,
    hand_global_valid: np.ndarray,
    handedness: np.ndarray,
) -> dict[str, Any]:
    """Analyze original MediaPipe slot flips, swap candidates, new/missing hands, and jumps."""
    handedness_flips = 0
    two_hand_swap_candidates = 0
    one_hand_slot_migrations = 0
    new_detections = 0
    missing_transitions = 0
    abrupt_global_jumps = 0
    swap_candidate_frames: list[dict[str, Any]] = []

    for t in range(len(frame_indices) - 1):
        if int(frame_indices[t + 1] - frame_indices[t]) != 1:
            continue

        for slot in (0, 1):
            prev_ok = bool(hand_mask[t, slot])
            curr_ok = bool(hand_mask[t + 1, slot])
            if not prev_ok and curr_ok:
                new_detections += 1
            elif prev_ok and not curr_ok:
                missing_transitions += 1
            elif prev_ok and curr_ok:
                if str(handedness[t, slot]) != str(handedness[t + 1, slot]):
                    handedness_flips += 1
                if hand_global_valid[t, slot] and hand_global_valid[t + 1, slot]:
                    step = float(np.linalg.norm(hand_global[t + 1, slot] - hand_global[t, slot]))
                    if step > ABRUPT_GLOBAL_THRESHOLD:
                        abrupt_global_jumps += 1

        # Two-hand crossed vs direct cost check
        both_prev = bool(hand_global_valid[t, 0] and hand_global_valid[t, 1])
        both_curr = bool(hand_global_valid[t + 1, 0] and hand_global_valid[t + 1, 1])
        if both_prev and both_curr:
            d00 = float(np.linalg.norm(hand_global[t + 1, 0] - hand_global[t, 0]))
            d11 = float(np.linalg.norm(hand_global[t + 1, 1] - hand_global[t, 1]))
            d01 = float(np.linalg.norm(hand_global[t + 1, 1] - hand_global[t, 0]))
            d10 = float(np.linalg.norm(hand_global[t + 1, 0] - hand_global[t, 1]))
            direct_cost = d00 + d11
            crossed_cost = d01 + d10
            if (direct_cost - crossed_cost) > AMBIGUITY_MARGIN and max(d01, d10) <= MAX_DISPLACEMENT:
                two_hand_swap_candidates += 1
                swap_candidate_frames.append({
                    "type": "two_hand_swap_candidate",
                    "frame_from": int(frame_indices[t]),
                    "frame_to": int(frame_indices[t + 1]),
                    "direct_cost": round(direct_cost, 4),
                    "crossed_cost": round(crossed_cost, 4),
                })
        elif int(hand_global_valid[t].sum()) == 1 and int(hand_global_valid[t + 1].sum()) == 1:
            s_prev = int(np.where(hand_global_valid[t])[0][0])
            s_curr = int(np.where(hand_global_valid[t + 1])[0][0])
            if s_prev != s_curr:
                cross_d = float(np.linalg.norm(hand_global[t + 1, s_curr] - hand_global[t, s_prev]))
                if cross_d <= MAX_DISPLACEMENT:
                    one_hand_slot_migrations += 1
                    swap_candidate_frames.append({
                        "type": "one_hand_slot_migration",
                        "frame_from": int(frame_indices[t]),
                        "frame_to": int(frame_indices[t + 1]),
                        "from_slot": s_prev,
                        "to_slot": s_curr,
                        "dist": round(cross_d, 4),
                    })

    return {
        "orig_handedness_flips": handedness_flips,
        "orig_two_hand_swap_candidates": two_hand_swap_candidates,
        "orig_one_hand_slot_migrations": one_hand_slot_migrations,
        "orig_total_swap_candidates": two_hand_swap_candidates + one_hand_slot_migrations,
        "orig_new_detections": new_detections,
        "orig_missing_transitions": missing_transitions,
        "orig_abrupt_global_jumps": abrupt_global_jumps,
        "swap_candidate_frames": swap_candidate_frames,
    }


def stabilize_video(
    norm_path: Path,
    raw_path: Path,
    output_dir: Path,
    max_disp: float = MAX_DISPLACEMENT,
    ambig_margin: float = AMBIGUITY_MARGIN,
    soft_penalty: float = HANDEDNESS_SOFT_PENALTY,
    max_gap: int = MAX_GAP_FRAMES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run conservative two-hand tracking on one normalized/raw NPZ pair."""
    with np.load(norm_path, allow_pickle=False) as norm, np.load(raw_path, allow_pickle=False) as raw:
        asset_id = _scalar_str(norm["asset_id"])
        canonical_label = _scalar_str(norm["canonical_label"])
        training_split = _scalar_str(norm["training_split"])
        frame_indices = norm["frame_indices"].astype(np.int32)
        timestamps_ms = norm["timestamps_ms"].astype(np.int64)

        hand_raw = norm["hand_landmarks_raw"].astype(np.float32)
        hand_local = norm["normalized_hand_local"].astype(np.float32)
        hand_global = norm["normalized_hand_global"].astype(np.float32)
        hand_scale = norm["hand_scale"].astype(np.float32)
        hand_mask = norm["hand_mask"].astype(np.bool_)
        handedness = norm["hand_handedness"].astype("<U5")
        handedness_score = norm["hand_handedness_score"].astype(np.float32)

        vm = norm["normalization_validity_masks"].astype(np.bool_)
        hand_global_valid = vm[:, 3:5]
        pose_xy = norm["normalized_pose_xy"].astype(np.float32)
        pose_z = norm["normalized_pose_z"].astype(np.float32)
        pose_mask = norm["pose_landmark_mask"].astype(np.bool_)
        raw_hand_mask = raw["hand_mask"].astype(np.bool_)
        if not np.array_equal(hand_mask, raw_hand_mask):
            raise ValueError(f"{asset_id}: hand_mask mismatch between raw and normalized NPZ")

    t_frames = int(len(frame_indices))
    orig_events = _analyze_original_events(
        frame_indices, hand_mask, hand_global, hand_global_valid, handedness
    )

    # Stabilized output buffers (never interpolate missing frames).
    stab_raw = np.zeros_like(hand_raw)
    stab_local = np.zeros_like(hand_local)
    stab_global = np.zeros_like(hand_global)
    stab_scale = np.zeros_like(hand_scale)
    stab_handedness = np.full((t_frames, 2), "", dtype="<U5")
    stab_score = np.zeros_like(handedness_score)
    stab_mask = np.zeros((t_frames, 2), dtype=np.bool_)
    stab_src_slot = np.full((t_frames, 2), -1, dtype=np.int8)
    ambiguous_frame = np.zeros((t_frames,), dtype=np.bool_)
    unassigned_slots = np.zeros((t_frames, 2), dtype=np.bool_)
    gap_from_prev_valid = np.full((t_frames, 2), -1, dtype=np.int32)

    # Persistent track state.
    last_pos: dict[int, np.ndarray | None] = {0: None, 1: None}
    last_frame_idx: dict[int, int | None] = {0: None, 1: None}
    last_src_slot: dict[int, int | None] = {0: None, 1: None}
    track_hist: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    track_segments = {0: 0, 1: 0}
    track_active_prev = {0: False, 1: False}
    gap_events: list[dict[str, Any]] = []
    ambiguous_frames_list: list[int] = []
    corrected_swaps = 0

    def assign_slot_to_track(t: int, slot: int, track: int, is_new_segment: bool) -> None:
        nonlocal corrected_swaps
        stab_raw[t, track] = hand_raw[t, slot]
        stab_local[t, track] = hand_local[t, slot]
        stab_global[t, track] = hand_global[t, slot]
        stab_scale[t, track] = hand_scale[t, slot]
        stab_handedness[t, track] = handedness[t, slot]
        stab_score[t, track] = handedness_score[t, slot]
        stab_mask[t, track] = True
        stab_src_slot[t, track] = np.int8(slot)

        prev_f = last_frame_idx[track]
        prev_s = last_src_slot[track]
        if prev_f is not None:
            gap = int(frame_indices[t] - prev_f)
            gap_from_prev_valid[t, track] = gap
            if not is_new_segment and prev_s is not None and prev_s != slot:
                corrected_swaps += 1
            if gap > 1:
                gap_events.append({
                    "track": track,
                    "from_frame": int(prev_f),
                    "to_frame": int(frame_indices[t]),
                    "missing_frames": gap - 1,
                    "reconnected": not is_new_segment,
                })
        if is_new_segment or not track_active_prev[track]:
            track_segments[track] += 1

        last_pos[track] = hand_global[t, slot].copy()
        last_frame_idx[track] = int(frame_indices[t])
        last_src_slot[track] = slot
        lbl = str(handedness[t, slot])
        if lbl:
            track_hist[track][lbl] += 1

    for t in range(t_frames):
        curr_f = int(frame_indices[t])
        det_slots = [s for s in (0, 1) if hand_global_valid[t, s]]

        # Expire tracks whose gap exceeds MAX_GAP_FRAMES (do not silently reconnect).
        eligible_tracks = []
        for trk in (0, 1):
            if last_frame_idx[trk] is not None and (curr_f - last_frame_idx[trk]) <= max_gap:
                eligible_tracks.append(trk)
            elif last_frame_idx[trk] is not None and (curr_f - last_frame_idx[trk]) > max_gap:
                last_pos[trk] = None
                last_frame_idx[trk] = None
                last_src_slot[trk] = None
                track_hist[trk].clear()

        if not det_slots:
            track_active_prev = {0: False, 1: False}
            continue

        def pair_cost(trk: int, slt: int) -> tuple[float, float]:
            pos_prev = last_pos[trk]
            assert pos_prev is not None
            dist = float(np.linalg.norm(hand_global[t, slt] - pos_prev))
            pen = _handedness_penalty(
                track_hist[trk], str(handedness[t, slt]), float(handedness_score[t, slt]), soft_penalty
            )
            return dist, dist + pen

        assigned_map: dict[int, int] = {}  # track -> slot
        new_seg_flags: dict[int, bool] = {}

        if len(eligible_tracks) == 0:
            # Cold start (first detection or after long gap): assign slots directly as new tracks.
            for idx, slt in enumerate(det_slots):
                assigned_map[idx] = slt
                new_seg_flags[idx] = True

        elif len(eligible_tracks) == 2 and len(det_slots) == 2:
            # Compare direct (0->0, 1->1) vs crossed (0->1, 1->0)
            d_00, c_00 = pair_cost(0, 0)
            d_11, c_11 = pair_cost(1, 1)
            d_01, c_01 = pair_cost(0, 1)
            d_10, c_10 = pair_cost(1, 0)

            direct_ok = (d_00 <= max_disp) and (d_11 <= max_disp)
            crossed_ok = (d_01 <= max_disp) and (d_10 <= max_disp)
            direct_cost = c_00 + c_11
            crossed_cost = c_01 + c_10

            if direct_ok and crossed_ok:
                if abs(direct_cost - crossed_cost) < ambig_margin:
                    ambiguous_frame[t] = True
                    ambiguous_frames_list.append(curr_f)
                    for slt in det_slots:
                        unassigned_slots[t, slt] = True
                elif crossed_cost < direct_cost:
                    assigned_map = {0: 1, 1: 0}
                    new_seg_flags = {0: not track_active_prev[0], 1: not track_active_prev[1]}
                else:
                    assigned_map = {0: 0, 1: 1}
                    new_seg_flags = {0: not track_active_prev[0], 1: not track_active_prev[1]}
            elif direct_ok:
                assigned_map = {0: 0, 1: 1}
                new_seg_flags = {0: not track_active_prev[0], 1: not track_active_prev[1]}
            elif crossed_ok:
                assigned_map = {0: 1, 1: 0}
                new_seg_flags = {0: not track_active_prev[0], 1: not track_active_prev[1]}
            else:
                ambiguous_frame[t] = True
                ambiguous_frames_list.append(curr_f)
                for slt in det_slots:
                    unassigned_slots[t, slt] = True

        elif len(eligible_tracks) == 2 and len(det_slots) == 1:
            slt = det_slots[0]
            d0, c0 = pair_cost(0, slt)
            d1, c1 = pair_cost(1, slt)
            ok0, ok1 = d0 <= max_disp, d1 <= max_disp
            if ok0 and ok1:
                if abs(c0 - c1) < ambig_margin:
                    ambiguous_frame[t] = True
                    ambiguous_frames_list.append(curr_f)
                    unassigned_slots[t, slt] = True
                elif c0 <= c1:
                    assigned_map = {0: slt}
                    new_seg_flags = {0: not track_active_prev[0]}
                else:
                    assigned_map = {1: slt}
                    new_seg_flags = {1: not track_active_prev[1]}
            elif ok0:
                assigned_map = {0: slt}
                new_seg_flags = {0: not track_active_prev[0]}
            elif ok1:
                assigned_map = {1: slt}
                new_seg_flags = {1: not track_active_prev[1]}
            else:
                unassigned_slots[t, slt] = True

        elif len(eligible_tracks) == 1 and len(det_slots) == 1:
            trk = eligible_tracks[0]
            slt = det_slots[0]
            d, _ = pair_cost(trk, slt)
            if d <= max_disp:
                assigned_map = {trk: slt}
                new_seg_flags = {trk: not track_active_prev[trk]}
            else:
                # Too far for continuous single-hand track: start the free track if available.
                other_trk = 1 - trk
                assigned_map = {other_trk: slt}
                new_seg_flags = {other_trk: True}

        elif len(eligible_tracks) == 1 and len(det_slots) == 2:
            trk = eligible_tracks[0]
            other_trk = 1 - trk
            d0, c0 = pair_cost(trk, 0)
            d1, c1 = pair_cost(trk, 1)
            ok0, ok1 = d0 <= max_disp, d1 <= max_disp
            if ok0 and ok1:
                if abs(c0 - c1) < ambig_margin:
                    ambiguous_frame[t] = True
                    ambiguous_frames_list.append(curr_f)
                    unassigned_slots[t, 0] = True
                    unassigned_slots[t, 1] = True
                elif c0 <= c1:
                    assigned_map = {trk: 0, other_trk: 1}
                    new_seg_flags = {trk: not track_active_prev[trk], other_trk: True}
                else:
                    assigned_map = {trk: 1, other_trk: 0}
                    new_seg_flags = {trk: not track_active_prev[trk], other_trk: True}
            elif ok0:
                assigned_map = {trk: 0, other_trk: 1}
                new_seg_flags = {trk: not track_active_prev[trk], other_trk: True}
            elif ok1:
                assigned_map = {trk: 1, other_trk: 0}
                new_seg_flags = {trk: not track_active_prev[trk], other_trk: True}
            else:
                unassigned_slots[t, 0] = True
                unassigned_slots[t, 1] = True

        for trk, slt in assigned_map.items():
            assign_slot_to_track(t, slt, trk, new_seg_flags[trk])

        track_active_prev = {0: 0 in assigned_map, 1: 1 in assigned_map}

    # Measure stabilized switches & abrupt jumps strictly on adjacent valid frames (diff == 1).
    stab_handedness_switches = 0
    stab_abrupt_global_jumps = 0
    for trk in (0, 1):
        for t in range(t_frames - 1):
            if int(frame_indices[t + 1] - frame_indices[t]) != 1:
                continue
            if stab_mask[t, trk] and stab_mask[t + 1, trk]:
                if str(stab_handedness[t, trk]) != str(stab_handedness[t + 1, trk]):
                    stab_handedness_switches += 1
                step = float(np.linalg.norm(stab_global[t + 1, trk] - stab_global[t, trk]))
                if step > ABRUPT_GLOBAL_THRESHOLD:
                    stab_abrupt_global_jumps += 1

    tracking_validity_masks = np.stack(
        [
            stab_mask[:, 0],
            stab_mask[:, 1],
            ambiguous_frame,
            unassigned_slots[:, 0],
            unassigned_slots[:, 1],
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
        # Preserved original observations
        orig_hand_mask=hand_mask,
        orig_hand_handedness=handedness,
        orig_hand_handedness_score=handedness_score,
        orig_hand_landmarks_raw=hand_raw,
        orig_normalized_hand_local=hand_local,
        orig_normalized_hand_global=hand_global,
        normalized_pose_xy=pose_xy,
        normalized_pose_z=pose_z,
        pose_landmark_mask=pose_mask,
        # Stabilized tracking outputs
        stabilized_hand_landmarks_raw=stab_raw,
        stabilized_hand_local=stab_local,
        stabilized_hand_global=stab_global,
        stabilized_hand_scale=stab_scale,
        stabilized_hand_handedness=stab_handedness,
        stabilized_hand_handedness_score=stab_score,
        stabilized_track_mask=stab_mask,
        stabilized_source_slot=stab_src_slot,
        stabilized_ambiguous_mask=ambiguous_frame,
        stabilized_unassigned_mask=unassigned_slots,
        gap_from_prev_valid_frame=gap_from_prev_valid,
        tracking_validity_masks=tracking_validity_masks,
    )

    total_segments = track_segments[0] + track_segments[1]
    extra_fragmentation = max(0, total_segments - (1 if stab_mask[:, 0].any() else 0) - (1 if stab_mask[:, 1].any() else 0))

    summary = {
        "asset_id": asset_id,
        "canonical_label": canonical_label,
        "frames": t_frames,
        "output_npz": str(out_path),
        **{k: v for k, v in orig_events.items() if k != "swap_candidate_frames"},
        "stab_handedness_switches": stab_handedness_switches,
        "stab_abrupt_global_jumps": stab_abrupt_global_jumps,
        "ambiguous_frames": int(ambiguous_frame.sum()),
        "unassigned_detections": int(unassigned_slots.sum()),
        "track_segments_total": total_segments,
        "track_fragmentation_breaks": extra_fragmentation,
        "corrected_events": corrected_swaps,
        "gap_events_count": len(gap_events),
    }

    viz_payload = {
        "asset_id": asset_id,
        "canonical_label": canonical_label,
        "frame_indices": frame_indices,
        "orig_mask": hand_mask,
        "orig_global": hand_global,
        "orig_handedness": handedness,
        "stab_mask": stab_mask,
        "stab_global": stab_global,
        "stab_handedness": stab_handedness,
        "ambiguous": ambiguous_frame,
    }
    return summary, viz_payload


def plot_timelines(output_dir: Path, viz_items: dict[str, dict[str, Any]]) -> Path:
    """Plot original vs stabilized wrist-Y timelines + handedness + ambiguity."""
    targets = [aid for aid in PLOT_TARGET_IDS if aid in viz_items]
    fig, axes = plt.subplots(len(targets), 2, figsize=(15, 4.2 * len(targets)), sharex=False)
    if len(targets) == 1:
        axes = np.asarray([axes])

    for row_i, aid in enumerate(targets):
        v = viz_items[aid]
        t = v["frame_indices"]

        ax_orig = axes[row_i, 0]
        ax_stab = axes[row_i, 1]

        for slot, color, name in ((0, "#1f77b4", "Orig Slot 0"), (1, "#ff7f0e", "Orig Slot 1")):
            m = v["orig_mask"][:, slot]
            y = np.where(m, v["orig_global"][:, slot, 1], np.nan)
            ax_orig.plot(t, y, "-o", markersize=3, linewidth=1.2, color=color, label=name)
            for idx in np.where(m)[0][::4]:
                lbl = "L" if str(v["orig_handedness"][idx, slot]) == "Left" else "R"
                ax_orig.text(t[idx], y[idx] - 0.05, lbl, fontsize=6.5, color=color, ha="center")

        for trk, color, name in ((0, "#2ca02c", "Stab Track 0"), (1, "#9467bd", "Stab Track 1")):
            m = v["stab_mask"][:, trk]
            y = np.where(m, v["stab_global"][:, trk, 1], np.nan)
            ax_stab.plot(t, y, "-o", markersize=3, linewidth=1.2, color=color, label=name)
            for idx in np.where(m)[0][::4]:
                lbl = "L" if str(v["stab_handedness"][idx, trk]) == "Left" else "R"
                ax_stab.text(t[idx], y[idx] - 0.05, lbl, fontsize=6.5, color=color, ha="center")

        amb_idx = np.where(v["ambiguous"])[0]
        for ai in amb_idx:
            ax_stab.axvspan(t[ai] - 0.4, t[ai] + 0.4, color="red", alpha=0.25)
        if amb_idx.size > 0:
            ax_stab.axvspan(t[amb_idx[0]] - 0.4, t[amb_idx[0]] + 0.4, color="red", alpha=0.25, label="Ambiguous")

        for ax, mode in ((ax_orig, "Original Slots"), (ax_stab, "Stabilized Tracks")):
            ax.invert_yaxis()
            ax.set_title(f"{aid} ({v['canonical_label']}) — {mode}")
            ax.set_xlabel("Frame index")
            ax.set_ylabel("Shoulder-norm Wrist Y")
            ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_png = output_dir / "tracking_comparison.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm-dir", type=Path, default=DEFAULT_NORM_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-disp", type=float, default=MAX_DISPLACEMENT)
    parser.add_argument("--ambig-margin", type=float, default=AMBIGUITY_MARGIN)
    parser.add_argument("--soft-penalty", type=float, default=HANDEDNESS_SOFT_PENALTY)
    parser.add_argument("--max-gap", type=int, default=MAX_GAP_FRAMES)
    args = parser.parse_args()

    norm_dir = args.norm_dir.resolve()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    norm_files = sorted(norm_dir.glob("*.npz"))
    if not norm_files:
        raise FileNotFoundError(f"No NPZ files found in {norm_dir}")

    per_video: list[dict[str, Any]] = []
    viz_items: dict[str, dict[str, Any]] = {}

    for norm_path in norm_files:
        raw_path = raw_dir / norm_path.name
        if not raw_path.is_file():
            raise FileNotFoundError(f"Raw NPZ not found: {raw_path}")
        summary, viz = stabilize_video(
            norm_path,
            raw_path,
            output_dir,
            max_disp=args.max_disp,
            ambig_margin=args.ambig_margin,
            soft_penalty=args.soft_penalty,
            max_gap=args.max_gap,
        )
        per_video.append(summary)
        if summary["asset_id"] in PLOT_TARGET_IDS:
            viz_items[summary["asset_id"]] = viz

    plot_path = plot_timelines(output_dir, viz_items)

    # Per-class aggregation
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_video:
        by_class[row["canonical_label"]].append(row)

    sum_fields = [
        "frames",
        "orig_handedness_flips",
        "orig_two_hand_swap_candidates",
        "orig_one_hand_slot_migrations",
        "orig_total_swap_candidates",
        "orig_abrupt_global_jumps",
        "stab_handedness_switches",
        "stab_abrupt_global_jumps",
        "ambiguous_frames",
        "unassigned_detections",
        "track_segments_total",
        "track_fragmentation_breaks",
        "corrected_events",
        "gap_events_count",
    ]
    per_class = []
    for label in sorted(by_class):
        rows = by_class[label]
        cls_entry = {"canonical_label": label, "videos": len(rows)}
        for fld in sum_fields:
            cls_entry[fld] = sum(int(r[fld]) for r in rows)
        per_class.append(cls_entry)

    overall = {"videos_processed": len(per_video)}
    for fld in sum_fields:
        overall[fld] = sum(int(r[fld]) for r in per_video)

    report = {
        "input_norm_dir": str(norm_dir),
        "input_raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "algorithm": {
            "method": "Conservative 2-hand assignment using normalized global wrist distance + soft handedness cue",
            "cost_function": "sum(||pos(slot_s, t) - pos(track_k, prev)||_2 + soft_penalty * I[label != dom_label(track_k)])",
            "max_displacement_shoulder_widths": args.max_disp,
            "ambiguity_margin": args.ambig_margin,
            "handedness_soft_penalty": args.soft_penalty,
            "max_gap_frames": args.max_gap,
            "abrupt_global_jump_threshold": ABRUPT_GLOBAL_THRESHOLD,
        },
        "overall": overall,
        "per_class": per_class,
        "per_video": per_video,
        "plot": str(plot_path),
    }

    lines = [
        "HAND TRACKING STABILIZATION PILOT REPORT",
        "=" * 60,
        f"Videos processed                : {overall['videos_processed']} ({overall['frames']} frames)",
        f"Original handedness flips       : {overall['orig_handedness_flips']}",
        f"Original swap candidates        : {overall['orig_total_swap_candidates']} "
        f"(2-hand={overall['orig_two_hand_swap_candidates']}, 1-hand={overall['orig_one_hand_slot_migrations']})",
        f"Original abrupt global jumps    : {overall['orig_abrupt_global_jumps']}",
        f"Stabilized handedness switches  : {overall['stab_handedness_switches']}",
        f"Stabilized abrupt global jumps  : {overall['stab_abrupt_global_jumps']}",
        f"Ambiguous assignments (frames)  : {overall['ambiguous_frames']}",
        f"Unassigned detections (slots)   : {overall['unassigned_detections']}",
        f"Track segments / frag. breaks   : {overall['track_segments_total']} / {overall['track_fragmentation_breaks']}",
        f"Corrected swap/migration events : {overall['corrected_events']}",
        "",
        "PER-CLASS SUMMARY:",
    ]
    for c in per_class:
        lines.append(
            f"  {c['canonical_label']:8s} | orig_flips={c['orig_handedness_flips']:2d} | "
            f"orig_swaps={c['orig_total_swap_candidates']:2d} | orig_jumps={c['orig_abrupt_global_jumps']:2d} | "
            f"stab_jumps={c['stab_abrupt_global_jumps']:2d} | corrected={c['corrected_events']:2d} | "
            f"ambig={c['ambiguous_frames']:2d} | unassign={c['unassigned_detections']:2d} | "
            f"frag_breaks={c['track_fragmentation_breaks']:2d}"
        )
    lines.append(f"\nTimeline comparison plot: {plot_path}")

    txt_text = "\n".join(lines) + "\n"
    json_path = output_dir / "tracking_report.json"
    txt_path = output_dir / "tracking_report.txt"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    txt_path.write_text(txt_text, encoding="utf-8")

    print(txt_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved text report: {txt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
