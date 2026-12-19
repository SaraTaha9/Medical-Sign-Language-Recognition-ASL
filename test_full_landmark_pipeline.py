#!/usr/bin/env python3
"""Unit and smoke tests for run_full_landmark_pipeline.py (no full dataset run)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from asl_med.paths import MEDIAPIPE_POSE_MODEL
from run_full_landmark_pipeline import (
    process_single_asset,
    select_eligible_assets,
    validate_existing_triplet,
    validate_stabilized_npz,
)


def _write_synthetic_triplet(root: Path, asset_id: str = "TST000001", split: str = "train", frames: int = 4) -> tuple[Path, Path, Path]:
    raw_dir = root / "raw" / split
    norm_dir = root / "normalized" / split
    stab_dir = root / "stabilized" / split
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)
    stab_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / f"{asset_id}.npz"
    norm_path = norm_dir / f"{asset_id}.npz"
    stab_path = stab_dir / f"{asset_id}.npz"

    fi = np.arange(frames, dtype=np.int32)
    ts = (fi * 33).astype(np.int64)

    hand_raw = np.zeros((frames, 2, 21, 3), dtype=np.float32)
    hand_mask = np.zeros((frames, 2), dtype=np.bool_)
    hand_mask[:, 0] = True
    # Valid non-degenerate hand in slot 0: wrist=(0.5, 0.5, 0), middle_mcp=(0.5, 0.4, 0)
    hand_raw[:, 0, :, :] = 0.5
    hand_raw[:, 0, 0, :] = [0.5, 0.5, 0.0]
    hand_raw[:, 0, 9, :] = [0.5, 0.4, 0.0]

    handedness = np.full((frames, 2), "", dtype="<U5")
    handedness[:, 0] = "Left"
    h_scores = np.zeros((frames, 2), dtype=np.float32)
    h_scores[:, 0] = 0.95

    pose_raw = np.zeros((frames, 33, 3), dtype=np.float32)
    pose_vis = np.zeros((frames, 33), dtype=np.float32)
    pose_pres = np.zeros((frames, 33), dtype=np.float32)
    pose_mask = np.zeros((frames, 33), dtype=np.bool_)
    # Shoulders 11 & 12 valid
    pose_raw[:, 11, :] = [0.4, 0.3, 0.0]
    pose_raw[:, 12, :] = [0.6, 0.3, 0.0]
    pose_vis[:, 11:13] = 0.99
    pose_pres[:, 11:13] = 0.99
    pose_mask[:, 11:13] = True

    np.savez_compressed(
        raw_path,
        asset_id=np.asarray(asset_id),
        canonical_label=np.asarray("PAIN"),
        training_split=np.asarray(split),
        fps=np.float32(30.0),
        frame_width=np.int32(640),
        frame_height=np.int32(480),
        frame_indices=fi,
        timestamps_ms=ts,
        hand_landmarks=hand_raw,
        hand_mask=hand_mask,
        frame_has_hand=np.ones((frames,), dtype=np.bool_),
        hand_handedness=handedness,
        hand_handedness_score=h_scores,
        pose_detected=np.ones((frames,), dtype=np.bool_),
        pose_landmarks=pose_raw,
        pose_visibility=pose_vis,
        pose_presence=pose_pres,
        pose_landmark_mask=pose_mask,
    )

    # Run real normalization + stabilization helpers from pilot modules on synthetic raw
    from normalize_landmarks_pilot import normalize_single_npz
    from stabilize_hand_tracks_pilot import stabilize_video

    normalize_single_npz(raw_path, norm_dir)
    stabilize_video(norm_path, raw_path, stab_dir)
    return raw_path, norm_path, stab_path


class FullLandmarkPipelineTests(unittest.TestCase):
    def test_select_eligible_assets_filters_and_detects_duplicates(self) -> None:
        rows = [
            {"asset_id": "A2", "canonical_label": "PAIN", "training_split": "test", "training_eligible": "true", "sample_id": "S2", "source_dataset": "x"},
            {"asset_id": "A1", "canonical_label": "BLOOD", "training_split": "train", "training_eligible": "true", "sample_id": "S1", "source_dataset": "x"},
            {"asset_id": "A3", "canonical_label": "SICK", "training_split": "train", "training_eligible": "false", "sample_id": "S3", "source_dataset": "x"},
        ]
        selected = select_eligible_assets(rows)
        self.assertEqual([r["asset_id"] for r in selected], ["A1", "A2"])

        with self.assertRaises(ValueError):
            select_eligible_assets(rows + [rows[0]])

    def test_validate_and_resume_rejects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_p, norm_p, stab_p = _write_synthetic_triplet(root)

            res = validate_existing_triplet(raw_p, norm_p, stab_p)
            self.assertTrue(res["valid"], msg=res)
            self.assertEqual(res["frames"], 4)

            # Resuming with valid triplet skips without re-extracting
            item = {
                "asset_id": "TST000001",
                "sample_id": "S1",
                "canonical_label": "PAIN",
                "training_split": "train",
                "source_dataset": "test",
            }
            with mock.patch("run_full_landmark_pipeline.extract_single_video") as mock_ext:
                row = process_single_asset(item, None, "should not be called", b"", root)
                self.assertEqual(row["status"], "skipped_validated")
                mock_ext.assert_not_called()

            # Corrupt stabilized NPZ with non-zero masked slot -> must fail validation
            with np.load(stab_p, allow_pickle=False) as arc:
                data = {k: arc[k].copy() for k in arc.files}
            data["stabilized_hand_local"][0, 1, 0, 0] = 9.9  # slot 1 is masked False
            np.savez_compressed(stab_p, **data)

            chk = validate_stabilized_npz(stab_p, 4)
            self.assertFalse(chk["valid"])
            res_after = validate_existing_triplet(raw_p, norm_p, stab_p)
            self.assertFalse(res_after["valid"])

    def test_single_video_failure_does_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_video = root / "missing.mp4"
            item = {
                "asset_id": "BAD000001",
                "sample_id": "S_BAD",
                "canonical_label": "PAIN",
                "training_split": "train",
                "source_dataset": "test",
            }
            row = process_single_asset(item, bad_video, "video file not found", b"", root)
            self.assertEqual(row["status"], "error")
            self.assertIn("video file not found", row["error"])

    def test_synthetic_end_to_end_extract_normalize_stabilize(self) -> None:
        pose_model = MEDIAPIPE_POSE_MODEL
        if not pose_model.is_file():
            self.skipTest("pose_landmarker_lite.task not available")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vid_path = root / "synthetic.mp4"
            writer = cv2.VideoWriter(
                str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for i in range(4):
                frame = np.full((120, 160, 3), 30 + i * 10, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            item = {
                "asset_id": "SYN000001",
                "sample_id": "S_SYN",
                "canonical_label": "PAIN",
                "training_split": "train",
                "source_dataset": "synthetic",
            }
            row = process_single_asset(
                item, vid_path, None, pose_model.read_bytes(), root / "out"
            )
            self.assertEqual(row["status"], "ok", msg=row)
            self.assertEqual(row["frames"], 4)
            self.assertTrue(row["raw_valid"])
            self.assertTrue(row["normalized_valid"])
            self.assertTrue(row["normalization_invariants_ok"])
            self.assertTrue(row["stabilized_valid"])


if __name__ == "__main__":
    unittest.main()
