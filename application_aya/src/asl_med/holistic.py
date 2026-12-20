"""Extraction MediaPipe Holistic au format GISLR (Kaggle asl-signs) et features partagées.

Ce module est la source unique de vérité pour :
  * l'extraction des landmarks d'une vidéo (fichier ou frames webcam) ;
  * la conversion landmarks -> positions normalisées (épaules) ;
  * la conversion positions -> features (positions, vitesses, indicateurs, dt).

Le script Kaggle (kaggle/asl_train.py) embarque une copie *identique* des fonctions
`positions_from_landmarks` et `features_from_positions` ; tests/test_holistic_parity.py
vérifie que les deux copies restent synchronisées.

Les conventions reprennent build_word_features.py (D = 300) :
  main gauche 21x2, main droite 21x2, 13 points de pose x2, 19 points de visage x2
  = 148 coordonnées, + 148 vitesses + 3 indicateurs + 1 dt.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np

SIZES = {"face": 468, "pose": 33, "left_hand": 21, "right_hand": 21}
POSE_IDX = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
FACE_IDX = [1, 10, 152, 33, 263, 133, 362, 159, 386, 145, 374, 61, 291, 13, 14, 105, 334, 0, 17]
N_POS = (21 + 21 + len(POSE_IDX) + len(FACE_IDX)) * 2  # 148
D_FEAT = 2 * N_POS + 4  # 300
T_MAX = 64
MIN_FRAMES = 4


# --------------------------------------------------------------------------- extraction
def _landmarks_to_array(lms, n: int) -> np.ndarray:
    out = np.full((n, 3), np.nan, dtype=np.float32)
    if lms is not None:
        for i, p in enumerate(lms.landmark[:n]):
            out[i] = (p.x, p.y, p.z)
    return out


class HolisticExtractor:
    """Enveloppe réutilisable autour de mediapipe.solutions.holistic (CPU)."""

    def __init__(self, model_complexity: int = 1):
        import mediapipe as mp

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        self._holistic.close()

    def reset(self) -> None:
        """Réinitialise le suivi temporel (à appeler entre deux clips indépendants)."""
        self._holistic.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process_rgb(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        res = self._holistic.process(rgb)
        return {
            "face": _landmarks_to_array(res.face_landmarks, 468),
            "pose": _landmarks_to_array(res.pose_landmarks, 33),
            # Convention MediaPipe Holistic (identique à GISLR) : main gauche/droite du sujet.
            "left_hand": _landmarks_to_array(res.left_hand_landmarks, 21),
            "right_hand": _landmarks_to_array(res.right_hand_landmarks, 21),
        }

    def process_frames(self, frames_rgb: Iterable[np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self.reset()
        per = {k: [] for k in SIZES}
        n = 0
        for rgb in frames_rgb:
            r = self.process_rgb(rgb)
            for k in SIZES:
                per[k].append(r[k])
            n += 1
        lm = {k: (np.stack(v) if v else np.zeros((0, SIZES[k], 3), np.float32)) for k, v in per.items()}
        return np.arange(n), lm


def iter_video_rgb(path: str | Path, max_frames: int = 600):
    """Lit une vidéo frame par frame (RGB) sans tout charger en mémoire."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        n = 0
        while n < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            n += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def extract_video(path: str | Path, extractor: HolisticExtractor | None = None):
    """Retourne (frames, lm) où lm[k] a la forme (T, n_k, 3) (x, y, z ; NaN si absent)."""
    own = extractor is None
    ex = extractor or HolisticExtractor()
    try:
        return ex.process_frames(iter_video_rgb(path))
    finally:
        if own:
            ex.close()


def load_gislr_parquet(path: str | Path):
    """Charge un fichier parquet GISLR en (frames, lm) au même format que extract_video."""
    import pandas as pd

    d = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(d["frame"].unique())
    fi = np.searchsorted(frames, d["frame"].to_numpy())
    li = d["landmark_index"].to_numpy()
    types = d["type"].to_numpy()
    xyz = d[["x", "y", "z"]].to_numpy(dtype=np.float32)
    lm = {k: np.full((len(frames), n, 3), np.nan, dtype=np.float32) for k, n in SIZES.items()}
    for k in SIZES:
        m = types == k
        lm[k][fi[m], li[m]] = xyz[m]
    return frames, lm


# ----------------------------------------------------------------- positions & features
# --- BEGIN SHARED (copié à l'identique dans kaggle/asl_train.py) ---
def positions_from_landmarks(frames, lm, t_max=64, min_frames=4):
    """Landmarks bruts -> (pos (T,148) float32 avec NaN, gap (T,), info) ou (None, raison).

    Normalisation : centre = milieu des épaules (par frame, médiane en repli),
    échelle = largeur d'épaules médiane du clip. Sous-échantillonnage uniforme à t_max.
    """
    frames = np.asarray(frames)
    T = len(frames)
    if T < min_frames:
        return None, "trop_court"
    if T > t_max:
        idx = np.linspace(0, T - 1, t_max).round().astype(int)
        frames = frames[idx]
        lm = {k: v[idx] for k, v in lm.items()}
        T = t_max
    lh = lm["left_hand"][:, :, :2]
    rh = lm["right_hand"][:, :, :2]
    left_ok = ~np.isnan(lh[:, :, 0]).all(axis=1)
    right_ok = ~np.isnan(rh[:, :, 0]).all(axis=1)
    if not (left_ok.any() or right_ok.any()):
        return None, "aucune_main"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sh = lm["pose"][:, [11, 12], :2]
        center = np.nanmean(sh, axis=1)
        width = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)
        c_med = np.nanmedian(center, axis=0)
        w_med = np.nanmedian(width)
    if not np.isfinite(w_med) or w_med < 1e-4 or not np.all(np.isfinite(c_med)):
        return None, "epaules_absentes"
    center = np.where(np.isnan(center), c_med, center)

    def norm(a):
        return (a - center[:, None, :]) / w_med

    parts = [norm(lh), norm(rh), norm(lm["pose"][:, POSE_IDX, :2]), norm(lm["face"][:, FACE_IDX, :2])]
    pos = np.concatenate([p.reshape(T, -1) for p in parts], axis=1).astype(np.float32)
    gap = np.diff(frames, prepend=frames[0]).astype(np.float32)
    info = {"n_frames": int(T), "left": float(left_ok.mean()), "right": float(right_ok.mean())}
    return (pos, gap, info), None


def features_from_positions(pos, gap):
    """(T,148) positions (NaN = absent) + gaps -> (X (T,300), M (T,300) bool)."""
    T = pos.shape[0]
    obs = ~np.isnan(pos)
    vel = np.zeros_like(pos)
    vobs = np.zeros_like(obs)
    vel[1:] = (pos[1:] - pos[:-1]) / np.maximum(gap[1:, None], 1.0)
    vobs[1:] = obs[1:] & obs[:-1]
    left_ok = obs[:, 0:42].any(axis=1)
    right_ok = obs[:, 42:84].any(axis=1)
    face_ok = obs[:, 110:148].any(axis=1)
    ind = np.stack([left_ok, right_ok, face_ok], axis=1).astype(np.float32)
    dt = (np.minimum(gap, 10.0) / 10.0)[:, None]
    X = np.concatenate([np.where(obs, pos, 0), np.where(vobs, vel, 0), ind, dt], axis=1).astype(np.float32)
    M = np.concatenate([obs, vobs, np.ones((T, 4), dtype=bool)], axis=1)
    return X, M
# --- END SHARED ---
