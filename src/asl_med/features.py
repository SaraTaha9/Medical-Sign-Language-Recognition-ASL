"""Landmark features for sign classification (NumPy only, no PyTorch needed).

Input  : stabilized NPZ files produced by ``run_full_landmark_pipeline.py``.
Output : fixed-length sequences ``(T, F)`` that a sequence model can consume.

Per-frame feature vector (F = 2 * 66 + 26 = 158):
    * for each of the 2 hand slots: 21x3 hand-local landmarks (wrist-centred,
      scale-normalised by the pipeline) + 2 global position (relative to the
      shoulders) + 1 presence flag  -> 66 values
    * 13 upper-body pose landmarks (x, y), shoulder-centred -> 26 values
Missing hands are zeros with presence flag 0 (never interpolated).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

N_HAND_SLOTS = 2
N_HAND_LM = 21
N_POSE_USED = 13  # nose, eyes, ears, mouth, shoulders, elbows (wrists come from hands)
HAND_DIM = N_HAND_LM * 3 + 2 + 1
FRAME_DIM = N_HAND_SLOTS * HAND_DIM + N_POSE_USED * 2  # 158
DEFAULT_T = 32

# The 10 glosses that have >= 35 usable clips; all others have 1-7 clips, which
# is not enough to train or to evaluate anything meaningful.
CORE_CLASSES: tuple[str, ...] = (
    "BLOOD", "COUGH", "DIZZY", "DOCTOR", "HEADACHE",
    "HOSPITAL", "MEDICINE", "NURSE", "PAIN", "SICK",
)

# MediaPipe pose left/right pairs inside the first 13 landmarks.
_POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12)]


@dataclass
class Sequence_:
    asset_id: str
    label: str
    split: str
    frames: np.ndarray  # (N, FRAME_DIM) variable length, un-resampled


def load_frames(npz_path: str | Path) -> Sequence_:
    """Read one stabilized NPZ and build the raw per-frame feature matrix."""
    with np.load(npz_path, allow_pickle=False) as d:
        local = d["stabilized_hand_local"].astype(np.float32)      # (N,2,21,3)
        glob = d["stabilized_hand_global"].astype(np.float32)      # (N,2,2)
        mask = d["stabilized_track_mask"].astype(np.float32)       # (N,2)
        pose = d["normalized_pose_xy"][:, :N_POSE_USED].astype(np.float32)  # (N,13,2)
        pmask = d["pose_landmark_mask"][:, :N_POSE_USED].astype(np.float32)
        n = local.shape[0]
        hands = np.concatenate(
            [
                (local * mask[:, :, None, None]).reshape(n, N_HAND_SLOTS, -1),
                glob * mask[:, :, None],
                mask[:, :, None],
            ],
            axis=2,
        ).reshape(n, -1)
        pose = (pose * pmask[:, :, None]).reshape(n, -1)
        frames = np.concatenate([hands, pose], axis=1).astype(np.float32)
        out = Sequence_(
            asset_id=str(d["asset_id"]),
            label=str(d["canonical_label"]),
            split=str(d["training_split"]),
            frames=np.nan_to_num(frames),
        )
    assert out.frames.shape[1] == FRAME_DIM
    return out


def resample(frames: np.ndarray, t: int = DEFAULT_T) -> np.ndarray:
    """Uniformly pick ``t`` frames (nearest index, so zeros are never blended)."""
    n = len(frames)
    idx = np.linspace(0, n - 1, t).round().astype(int)
    return frames[idx]


def mirror(frames: np.ndarray) -> np.ndarray:
    """Left/right mirror a (T, FRAME_DIM) sequence (valid for left-handed signers)."""
    f = frames.copy()
    t = f.shape[0]
    hands = f[:, : N_HAND_SLOTS * HAND_DIM].reshape(t, N_HAND_SLOTS, HAND_DIM)
    lm = hands[:, :, : N_HAND_LM * 3].reshape(t, N_HAND_SLOTS, N_HAND_LM, 3)
    lm[..., 0] *= -1
    hands[:, :, N_HAND_LM * 3] *= -1  # global x (flag/zeros unaffected)
    hands = hands[:, ::-1]            # swap the two slots
    pose = f[:, N_HAND_SLOTS * HAND_DIM:].reshape(t, N_POSE_USED, 2).copy()
    pose[..., 0] *= -1
    for a, b in _POSE_SWAP:
        pose[:, [a, b]] = pose[:, [b, a]]
    f[:, : N_HAND_SLOTS * HAND_DIM] = hands.reshape(t, -1)
    f[:, N_HAND_SLOTS * HAND_DIM:] = pose.reshape(t, -1)
    return f


def augment(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-time augmentation on a variable-length (N, FRAME_DIM) sequence."""
    n = len(frames)
    # random temporal crop (keep 80-100 % of the clip)
    keep = max(8, int(n * rng.uniform(0.8, 1.0)))
    start = rng.integers(0, max(1, n - keep + 1))
    f = frames[start : start + keep].copy()
    if rng.random() < 0.5:
        f = mirror(f)
    # small gaussian jitter on present values only
    noise = rng.normal(0, 0.01, f.shape).astype(np.float32)
    f = np.where(f != 0, f + noise, 0.0).astype(np.float32)
    # random global scale of hand-local + pose coordinates
    f *= np.float32(rng.uniform(0.92, 1.08))
    # random frame dropout (simulates tracking loss) on hand blocks
    drop = rng.random(len(f)) < 0.08
    f[drop, : N_HAND_SLOTS * HAND_DIM] = 0.0
    return f


def add_velocity(seq: np.ndarray) -> np.ndarray:
    """Concatenate first differences -> (T, 2*FRAME_DIM)."""
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    return np.concatenate([seq, vel], axis=1)


def load_split(
    stabilized_dir: str | Path,
    classes: Sequence[str] = CORE_CLASSES,
) -> dict[str, list[Sequence_]]:
    """Load every NPZ under ``stabilized_dir/{train,validation,test}`` for ``classes``."""
    out: dict[str, list[Sequence_]] = {"train": [], "validation": [], "test": []}
    wanted = set(classes)
    for split in out:
        for p in sorted((Path(stabilized_dir) / split).glob("*.npz")):
            s = load_frames(p)
            if s.label in wanted:
                out[split].append(s)
    return out


def pooled_stats(seq: np.ndarray) -> np.ndarray:
    """Hand-crafted clip descriptor for classical (sklearn) baselines."""
    seq = add_velocity(seq)
    return np.concatenate([seq.mean(0), seq.std(0), seq.max(0), seq.min(0)])


def class_names(classes: Iterable[str] = CORE_CLASSES) -> list[str]:
    return list(classes)
