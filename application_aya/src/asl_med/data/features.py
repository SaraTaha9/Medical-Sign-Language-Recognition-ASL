"""Feature engineering for the stabilized landmark NPZ files (Phase 6, step 2).

Pure NumPy/pandas on purpose: nothing here imports PyTorch, so the logic can be
unit-tested and reused (analysis, inference) without a deep-learning stack.

Per-frame feature layout (``FEATURE_DIM`` = 383 channels)::

    [  0:126]  stabilized_hand_local   (2 hands x 21 joints x xyz)
    [126:130]  stabilized_hand_global  (2 hands x xy)
    [130:164]  normalized_pose_xy      (17 upper-body landmarks x xy)
    [164:181]  normalized_pose_z       (17 landmarks)
    [181:362]  first-order velocity of the 181 position channels (units / second)
    [362:364]  stabilized_track_mask   (indicator)
    [364:381]  effective_pose_mask     (indicator)
    [381:382]  stabilized_ambiguous_mask (indicator)
    [382:383]  dt in seconds since the previous frame (from ``timestamps_ms``)

A boolean ``valid`` matrix with the same shape tells which channels are really
observed. Masked-out coordinates are stored as 0.0 in the NPZ files and must
never be read as observations, so every masked entry is forced to 0 here and
flagged invalid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from asl_med.paths import ProjectPaths, get_paths

TARGET_CLASSES: tuple[str, ...] = (
    "BLOOD", "COUGH", "DIZZY", "DOCTOR", "HEADACHE",
    "HOSPITAL", "MEDICINE", "NURSE", "PAIN", "SICK",
)
SPLITS: tuple[str, ...] = ("train", "validation", "test")

N_HANDS = 2
N_HAND_JOINTS = 21
N_POSE = 17
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

HAND_LOCAL = slice(0, 126)
HAND_GLOBAL = slice(126, 130)
POSE_XY = slice(130, 164)
POSE_Z = slice(164, 181)
N_POSITION = 181
POSITION = slice(0, N_POSITION)
VELOCITY = slice(N_POSITION, 2 * N_POSITION)          # 181:362
INDICATORS = slice(2 * N_POSITION, 2 * N_POSITION + 20)  # 362:382
DT_INDEX = 2 * N_POSITION + 20                          # 382
FEATURE_DIM = DT_INDEX + 1                              # 383

# Channels that get z-scored (positions, velocities, dt). Indicators stay 0/1.
NORMALIZABLE = np.zeros(FEATURE_DIM, dtype=bool)
NORMALIZABLE[POSITION] = True
NORMALIZABLE[VELOCITY] = True
NORMALIZABLE[DT_INDEX] = True

REQUIRED_KEYS: tuple[str, ...] = (
    "asset_id", "canonical_label", "training_split", "timestamps_ms",
    "stabilized_hand_local", "stabilized_hand_global", "stabilized_track_mask",
    "normalized_pose_xy", "normalized_pose_z", "pose_landmark_mask",
    "stabilized_ambiguous_mask",
)


def label_to_idx(classes: Sequence[str] = TARGET_CLASSES) -> dict[str, int]:
    """Deterministic label encoding: alphabetical order."""
    return {name: i for i, name in enumerate(sorted(classes))}


def effective_pose_mask(pose_landmark_mask: np.ndarray) -> np.ndarray:
    """Pose validity once the shoulder-normalization anomaly is corrected.

    The pose is normalized with the shoulders. When either shoulder is invalid,
    the normalized coordinates are zeroed even though other landmarks can still
    be flagged valid, so a frame is usable only if both shoulders are valid.
    """
    mask = np.asarray(pose_landmark_mask, dtype=bool)
    shoulder_valid = mask[:, LEFT_SHOULDER] & mask[:, RIGHT_SHOULDER]
    return mask & shoulder_valid[:, None]


def frame_dt_seconds(timestamps_ms: np.ndarray) -> np.ndarray:
    """Real time elapsed since the previous frame (0 for the first frame)."""
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    dt = np.zeros(ts.shape[0], dtype=np.float64)
    if ts.shape[0] > 1:
        dt[1:] = np.diff(ts) / 1000.0
    return dt


def _check_shape(name: str, arr: np.ndarray, expected: tuple[int, ...]) -> None:
    if tuple(arr.shape) != expected:
        raise ValueError(f"{name}: shape {tuple(arr.shape)} != expected {expected}")


def build_features(npz: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(features, valid)``, both of shape ``(T, FEATURE_DIM)``.

    ``features`` is float32 with every unobserved entry set to 0; ``valid`` is
    a bool matrix telling which entries are real observations.
    """
    ts = np.asarray(npz["timestamps_ms"])
    T = int(ts.shape[0])
    track = np.asarray(npz["stabilized_track_mask"], dtype=bool)
    hand_local = np.asarray(npz["stabilized_hand_local"], dtype=np.float32)
    hand_global = np.asarray(npz["stabilized_hand_global"], dtype=np.float32)
    pose_xy = np.asarray(npz["normalized_pose_xy"], dtype=np.float32)
    pose_z = np.asarray(npz["normalized_pose_z"], dtype=np.float32)
    pose_mask = np.asarray(npz["pose_landmark_mask"], dtype=bool)
    ambiguous = np.asarray(npz["stabilized_ambiguous_mask"], dtype=bool)

    _check_shape("stabilized_track_mask", track, (T, N_HANDS))
    _check_shape("stabilized_hand_local", hand_local, (T, N_HANDS, N_HAND_JOINTS, 3))
    _check_shape("stabilized_hand_global", hand_global, (T, N_HANDS, 2))
    _check_shape("normalized_pose_xy", pose_xy, (T, N_POSE, 2))
    _check_shape("normalized_pose_z", pose_z, (T, N_POSE))
    _check_shape("pose_landmark_mask", pose_mask, (T, N_POSE))
    _check_shape("stabilized_ambiguous_mask", ambiguous, (T,))

    eff_pose = effective_pose_mask(pose_mask)

    position = np.concatenate(
        [
            hand_local.reshape(T, -1),
            hand_global.reshape(T, -1),
            pose_xy.reshape(T, -1),
            pose_z,
        ],
        axis=1,
    )
    pos_valid = np.concatenate(
        [
            np.repeat(track, N_HAND_JOINTS * 3, axis=1),
            np.repeat(track, 2, axis=1),
            np.repeat(eff_pose, 2, axis=1),
            eff_pose,
        ],
        axis=1,
    )
    position = np.where(pos_valid, position, 0.0).astype(np.float32)
    if not np.isfinite(position).all():
        raise ValueError("non-finite value found in a valid landmark coordinate")

    dt = frame_dt_seconds(ts)
    velocity = np.zeros_like(position)
    vel_valid = np.zeros_like(pos_valid)
    if T > 1:
        dt_next = dt[1:, None]
        ok = pos_valid[1:] & pos_valid[:-1] & (dt_next > 0)
        safe_dt = np.where(dt_next > 0, dt_next, 1.0)
        diff = (position[1:].astype(np.float64) - position[:-1]) / safe_dt
        velocity[1:] = np.where(ok, diff, 0.0).astype(np.float32)
        vel_valid[1:] = ok

    indicators = np.concatenate(
        [track.astype(np.float32), eff_pose.astype(np.float32),
         ambiguous[:, None].astype(np.float32)],
        axis=1,
    )
    dt_feat = np.clip(dt, 0.0, None).astype(np.float32)[:, None]

    features = np.concatenate([position, velocity, indicators, dt_feat], axis=1)
    valid = np.concatenate(
        [pos_valid, vel_valid, np.ones((T, indicators.shape[1] + 1), dtype=bool)],
        axis=1,
    )
    assert features.shape == (T, FEATURE_DIM) and valid.shape == features.shape
    return features.astype(np.float32), valid


def load_npz_arrays(npz_path: Path | str) -> dict[str, Any]:
    """Read only the keys needed from a stabilized NPZ (no pickle)."""
    with np.load(Path(npz_path), allow_pickle=False) as z:
        missing = [k for k in REQUIRED_KEYS if k not in z.files]
        if missing:
            raise KeyError(f"{npz_path}: missing NPZ keys {missing}")
        data = {k: z[k] for k in REQUIRED_KEYS}
    for key in ("asset_id", "canonical_label", "training_split"):
        data[key] = str(data[key])
    return data


# --------------------------------------------------------------------------
# Split index
# --------------------------------------------------------------------------
def load_split_records(
    split: str,
    paths: ProjectPaths | None = None,
    classes: Sequence[str] = TARGET_CLASSES,
) -> list[dict[str, Any]]:
    """Training-eligible clips of ``split`` for ``classes``, sorted by asset_id.

    Uses the existing ``split_manifest.csv`` as-is: splits are never recomputed.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    cfg = paths or get_paths()
    manifest = pd.read_csv(cfg.SPLIT_MANIFEST, encoding="utf-8-sig")
    eligible = manifest["training_eligible"].astype(str).str.lower() == "true"
    rows = manifest[
        eligible
        & (manifest["training_split"] == split)
        & (manifest["canonical_label"].isin(list(classes)))
    ].sort_values("asset_id")

    records: list[dict[str, Any]] = []
    for row in rows.itertuples(index=False):
        records.append(
            {
                "asset_id": str(row.asset_id),
                "sample_id": str(row.sample_id),
                "group_id": str(row.group_id),
                "label": str(row.canonical_label),
                "source_dataset": str(row.source_dataset),
                "split": split,
                "npz_path": cfg.LANDMARKS_STABILIZED_DIR / split / f"{row.asset_id}.npz",
            }
        )
    missing = [r["npz_path"] for r in records if not r["npz_path"].is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} stabilized NPZ file(s) missing for split {split!r}; "
            f"first: {missing[:3]}"
        )
    if len({r["asset_id"] for r in records}) != len(records):
        raise ValueError(f"duplicate asset_id in split {split!r}")
    return records


# --------------------------------------------------------------------------
# Normalization statistics (fitted on the TRAIN split only)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureStats:
    """Per-channel mean/std used to z-score features."""

    mean: np.ndarray
    std: np.ndarray
    clip: float = 10.0
    meta: dict[str, Any] | None = None

    def apply(self, features: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Z-score normalizable channels; unobserved entries stay exactly 0."""
        out = features.astype(np.float32, copy=True)
        n = NORMALIZABLE
        z = (features[:, n] - self.mean[n]) / self.std[n]
        z = np.clip(z, -self.clip, self.clip)
        out[:, n] = np.where(valid[:, n], z, 0.0)
        return out

    def to_json(self, path: Path | str) -> None:
        payload = {
            "version": 1,
            "feature_dim": FEATURE_DIM,
            "clip": self.clip,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "meta": self.meta or {},
        }
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> "FeatureStats":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["feature_dim"] != FEATURE_DIM:
            raise ValueError("feature_dim mismatch between stats file and code")
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            clip=float(payload["clip"]),
            meta=payload.get("meta"),
        )


class RunningStats:
    """Streaming mean/std over *valid* entries only."""

    def __init__(self) -> None:
        self.count = np.zeros(FEATURE_DIM, dtype=np.int64)
        self.total = np.zeros(FEATURE_DIM, dtype=np.float64)
        self.total_sq = np.zeros(FEATURE_DIM, dtype=np.float64)

    def update(self, features: np.ndarray, valid: np.ndarray) -> None:
        x = np.where(valid, features, 0.0).astype(np.float64)
        self.count += valid.sum(axis=0)
        self.total += x.sum(axis=0)
        self.total_sq += (x * x).sum(axis=0)

    def finalize(self, clip: float = 10.0, min_std: float = 1e-3,
                 meta: dict[str, Any] | None = None) -> FeatureStats:
        n = np.maximum(self.count, 1)
        mean = self.total / n
        var = np.maximum(self.total_sq / n - mean**2, 0.0)
        std = np.maximum(np.sqrt(var), min_std)
        empty = self.count == 0
        mean = np.where(empty, 0.0, mean)
        std = np.where(empty, 1.0, std)
        # Indicators are left untouched (identity transform).
        mean = np.where(NORMALIZABLE, mean, 0.0)
        std = np.where(NORMALIZABLE, std, 1.0)
        return FeatureStats(mean=mean, std=std, clip=clip, meta=meta)


def compute_feature_stats(
    records: Sequence[Mapping[str, Any]],
    clip: float = 10.0,
) -> FeatureStats:
    """Fit normalization statistics. Refuses anything that is not train data."""
    bad = sorted({r["split"] for r in records if r["split"] != "train"})
    if bad:
        raise ValueError(f"statistics must be fitted on train only, got splits {bad}")
    if not records:
        raise ValueError("no records to compute statistics from")
    running = RunningStats()
    for rec in records:
        feats, valid = build_features(load_npz_arrays(rec["npz_path"]))
        running.update(feats, valid)
    return running.finalize(
        clip=clip,
        meta={"source_split": "train", "n_clips": len(records),
              "classes": sorted({r["label"] for r in records})},
    )
