"""Interface d'inférence vidéo ASL et assemblage simple en anglais."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

NOT_CONNECTED_MESSAGE = "Modèle non connecté pour l'instant"

_MEDICAL_MODEL_CACHE: tuple[Any, list[str]] | None = None


def _load_medical_model() -> tuple[Any, list[str]]:
    """Charge et met en cache le modèle BiGRU médical (CPU, mode eval)."""
    global _MEDICAL_MODEL_CACHE
    if _MEDICAL_MODEL_CACHE is not None:
        return _MEDICAL_MODEL_CACHE

    import torch

    from asl_med.models.bigru import BiGRUClassifier
    from asl_med.paths import OUTPUT_ROOT

    ckpt_path = OUTPUT_ROOT / "experiments" / "bigru_base_s2" / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint médical introuvable : {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_names = [str(name) for name in ckpt["class_names"]]
    model = BiGRUClassifier(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _MEDICAL_MODEL_CACHE = (model, class_names)
    return _MEDICAL_MODEL_CACHE


def predict_medical(video_path: str | Path) -> dict[str, Any]:
    """Prédit un signe médical à partir d'une vidéo ASL isolée.

    Retourne un dictionnaire :
    ``{"top3": [(libellé, probabilité), ...], "n_frames": T, "hand_ratio": float}``.
    """
    path = Path(video_path)
    if not path.is_file():
        raise ValueError(f"Fichier vidéo introuvable : {path}")

    import numpy as np
    import torch

    from asl_med.data.features import INDICATORS, build_features, load_npz_arrays
    from asl_med.paths import MEDIAPIPE_POSE_MODEL
    from extract_landmarks_pilot import extract_single_video
    from normalize_landmarks_pilot import normalize_single_npz
    from stabilize_hand_tracks_pilot import stabilize_video

    if not MEDIAPIPE_POSE_MODEL.is_file():
        raise FileNotFoundError(
            f"Modèle MediaPipe Pose introuvable : {MEDIAPIPE_POSE_MODEL}"
        )
    pose_model_bytes = MEDIAPIPE_POSE_MODEL.read_bytes()

    item = {
        "asset_id": "clip",
        "canonical_label": "PAIN",
        "training_split": "inference",
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        raw_dir = tmp_root / "raw"
        norm_dir = tmp_root / "normalized"
        stab_dir = tmp_root / "stabilized"
        raw_dir.mkdir(parents=True, exist_ok=True)
        norm_dir.mkdir(parents=True, exist_ok=True)
        stab_dir.mkdir(parents=True, exist_ok=True)

        raw_rec = extract_single_video(item, path, None, pose_model_bytes, raw_dir)
        n_raw_frames = int(raw_rec.get("frames", 0))
        if raw_rec.get("status") != "ok" or not raw_rec.get("npz_path"):
            if n_raw_frames <= 0:
                raise ValueError(
                    "Aucune frame n'a pu être lue dans la vidéo. "
                    "Vérifiez le format ou l'intégrité du fichier."
                )
            detail = raw_rec.get("error") or raw_rec.get("status")
            raise ValueError(f"Échec de l'extraction des landmarks : {detail}")

        if n_raw_frames <= 0:
            raise ValueError("Aucune frame détectée dans la vidéo.")

        if float(raw_rec.get("hand_detection_ratio", 0.0)) <= 0.0:
            raise ValueError(
                "Aucune main n'a été détectée dans la vidéo. "
                "Veuillez réessayer avec les mains bien visibles."
            )

        raw_path = Path(raw_rec["npz_path"])
        norm_rec, _ = normalize_single_npz(raw_path, norm_dir)
        norm_val = norm_rec.get("validation", {})
        if not norm_val.get("valid", False):
            issues = ", ".join(norm_val.get("issues", [])) or "données invalides"
            raise ValueError(f"Échec de la normalisation des landmarks : {issues}")

        norm_path = Path(norm_rec["output_npz"])
        stab_summary, _ = stabilize_video(norm_path, raw_path, stab_dir)
        stab_path = Path(stab_summary["output_npz"])
        if not stab_path.is_file():
            raise ValueError("Échec de la stabilisation des pistes de mains.")

        arrays = load_npz_arrays(stab_path)
        feats, _valid = build_features(arrays)

    n_frames = int(feats.shape[0])
    if n_frames <= 0:
        raise ValueError("Aucune frame exploitable après extraction des features.")

    # Canaux indicateurs 0-1 = stabilized_track_mask (main 0 et main 1).
    hand_ratio = float((feats[:, INDICATORS][:, :2].sum(axis=1) > 0).mean())
    if hand_ratio <= 0.0:
        raise ValueError(
            "Aucune main n'a pu être suivie dans la vidéo "
            "(vérifiez que vos mains et vos épaules sont bien visibles)."
        )

    model, class_names = _load_medical_model()
    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).unsqueeze(0)
    lengths = torch.tensor([n_frames], dtype=torch.long)

    with torch.no_grad():
        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    k = min(3, len(class_names))
    top_probs, top_indices = torch.topk(probs, k=k)
    top3 = [
        (class_names[int(idx)], float(prob))
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist())
    ]

    return {
        "top3": top3,
        "n_frames": n_frames,
        "hand_ratio": hand_ratio,
    }


def predict_words(video_path: str | Path) -> list[tuple[str, float]]:
    """Prédit un signe du vocabulaire courant à partir d'une vidéo ASL isolée."""
    raise NotImplementedError(NOT_CONNECTED_MESSAGE)


def signs_to_english(signs: list[str]) -> str:
    """Construit une phrase anglaise simple par règles sans conjuguer ni interpréter.

    Exemple : ["hello", "DOCTOR", "PAIN"] -> "Hello. Doctor. Pain."
    """
    parts: list[str] = []
    for sign in signs:
        cleaned = str(sign).strip()
        if not cleaned:
            continue
        parts.append(f"{cleaned.lower().capitalize()}.")
    return " ".join(parts)
