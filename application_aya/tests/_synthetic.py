"""Tiny synthetic stabilized-NPZ generator shared by the Phase 6 tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from asl_med.paths import ProjectPaths


def make_arrays(T=10, *, label="PAIN", split="train", asset="AYA000001", seed=0,
                track=None, pose_mask=None, ts=None):
    rng = np.random.default_rng(seed)
    track = np.ones((T, 2), bool) if track is None else np.asarray(track, bool)
    pose_mask = np.ones((T, 17), bool) if pose_mask is None else np.asarray(pose_mask, bool)
    hl = rng.normal(size=(T, 2, 21, 3)).astype(np.float32)
    hg = rng.normal(size=(T, 2, 2)).astype(np.float32)
    pxy = rng.normal(size=(T, 17, 2)).astype(np.float32)
    pz = rng.normal(size=(T, 17)).astype(np.float32)
    # Same convention as the real files: masked coordinates are stored as 0.0,
    # and frames without both shoulders have a fully zeroed normalized pose.
    hl[~track] = 0
    hg[~track] = 0
    shoulders = pose_mask[:, 11] & pose_mask[:, 12]
    pxy[~shoulders] = 0
    pz[~shoulders] = 0
    pxy[~pose_mask] = 0
    pz[~pose_mask] = 0
    ts = (np.arange(T) * 33).astype(np.int64) if ts is None else np.asarray(ts, np.int64)
    return {
        "asset_id": np.array(asset), "canonical_label": np.array(label),
        "training_split": np.array(split), "timestamps_ms": ts,
        "stabilized_hand_local": hl, "stabilized_hand_global": hg,
        "stabilized_track_mask": track, "normalized_pose_xy": pxy,
        "normalized_pose_z": pz, "pose_landmark_mask": pose_mask,
        "stabilized_ambiguous_mask": np.zeros(T, bool),
    }


def make_project(tmp_path: Path) -> ProjectPaths:
    """Mini project: PAIN/SICK clips in 3 splits + one ineligible + one other class."""
    paths = ProjectPaths(PROJECT_ROOT=tmp_path, DATASET_ROOT=tmp_path / "ds",
                         OUTPUT_ROOT=tmp_path / "out")
    (paths.DATASET_ROOT / "annotations").mkdir(parents=True)
    rows = [
        # asset, split, label, eligible, has_npz
        ("AYA000001", "train", "PAIN", True, True),
        ("AYA000002", "train", "PAIN", True, True),
        ("AYA000003", "train", "PAIN", True, True),
        ("AYA000004", "train", "SICK", True, True),
        ("AYA000005", "validation", "PAIN", True, True),
        ("AYA000006", "validation", "SICK", True, True),
        ("AYA000007", "test", "PAIN", True, True),
        ("AYA000008", "test", "SICK", True, True),
        ("AYA000009", "train", "PAIN", False, False),   # not eligible
        ("AYA000010", "train", "ALLERGY", True, True),  # other class
    ]
    records = []
    for i, (asset, split, label, elig, has_npz) in enumerate(rows):
        records.append({
            "sample_id": f"S{i}", "group_id": f"g{i}", "training_split": split,
            "canonical_label": label, "source_dataset": "synthetic",
            "asset_id": asset, "training_eligible": str(elig).lower(),
        })
        if has_npz:
            d = paths.LANDMARKS_STABILIZED_DIR / split
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f"{asset}.npz",
                     **make_arrays(T=8 + i, label=label, split=split, asset=asset, seed=i))
    pd.DataFrame(records).to_csv(paths.SPLIT_MANIFEST, index=False, encoding="utf-8-sig")
    return paths
