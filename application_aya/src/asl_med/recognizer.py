"""Reconnaissance ASL à partir de landmarks Holistic, avec le modèle exporté par kaggle/asl_train.py.

Ordre de recherche du modèle :
  1. models/kaggle/asl_model.pt   (entraînement GPU Kaggle, modèle de référence)
  2. models/local/asl_model.pt    (entraînement CPU local provisoire, même format)
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asl_med.holistic import T_MAX, features_from_positions, positions_from_landmarks

ROOT = Path(__file__).resolve().parents[2]
MODEL_CANDIDATES = [ROOT / "models" / "kaggle" / "asl_model.pt", ROOT / "models" / "local" / "asl_model.pt"]


def _load_train_module():
    spec = importlib.util.spec_from_file_location("asl_train", ROOT / "kaggle" / "asl_train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["asl_train"] = mod
    spec.loader.exec_module(mod)
    return mod


class Recognizer:
    def __init__(self, path: Path | None = None):
        import torch

        path = path or next((p for p in MODEL_CANDIDATES if p.exists()), None)
        if path is None:
            raise FileNotFoundError("Aucun modèle trouvé (models/kaggle/asl_model.pt ou models/local/asl_model.pt).")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.path = path
        self.origin = "kaggle" if "kaggle" in path.parts else "local"
        self.classes: list[str] = list(ck["class_names"])
        self.arch: str = ck["arch"]
        self.metrics = ck.get("metrics", {})
        self.class_source = ck.get("class_source", {})
        self.mean = np.asarray(ck["mean"], np.float32)
        self.std = np.asarray(ck["std"], np.float32)
        train = _load_train_module()
        self.model = train.make_model(self.arch, len(self.classes))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    def info(self) -> dict:
        def pick(m):
            return {k: m.get(k) for k in ("macro_f1", "accuracy", "top5_accuracy", "n")} if m else None
        met = {}
        for split in ("validation", "test"):
            s = self.metrics.get(split, {})
            met[split] = {k: pick(v) for k, v in s.items()}
        return {"origin": self.origin, "arch": self.arch, "n_classes": len(self.classes),
                "classes": self.classes, "metrics": met, "path": str(self.path.relative_to(ROOT))}

    def predict_landmarks(self, frames, lm, topk: int = 5) -> dict:
        import torch

        res, why = positions_from_landmarks(frames, lm, t_max=T_MAX)
        if res is None:
            reasons = {"trop_court": "Séquence trop courte", "aucune_main": "Aucune main détectée",
                       "epaules_absentes": "Épaules non visibles : reculez un peu"}
            return {"ok": False, "reason": reasons.get(why, why)}
        pos, gap, info = res
        X, _ = features_from_positions(pos, gap)
        X = np.clip((X - self.mean) / self.std, -10, 10).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X)[None], torch.tensor([len(X)]))
            p = torch.softmax(logits, -1)[0].numpy()
        order = np.argsort(-p)[:topk]
        return {"ok": True, "top": [{"gloss": self.classes[i], "p": float(p[i])} for i in order],
                "n_frames": info["n_frames"], "hands": {"left": info["left"], "right": info["right"]}}


@dataclass
class Segmenter:
    """Découpe un flux de frames en signes isolés.

    Un signe commence quand une main est visible pendant `start_frames` frames et se termine
    quand les mains disparaissent (ou restent immobiles) pendant `end_frames` frames.
    Les numéros de frame sont dérivés de l'horodatage à 30 i/s, comme dans GISLR.
    """

    start_frames: int = 3
    end_frames: int = 8
    still_thresh: float = 0.004
    max_frames: int = 90
    min_frames: int = 8
    preroll: int = 4
    _buf: list = field(default_factory=list)
    _pre: list = field(default_factory=list)
    _active: bool = False
    _on: int = 0
    _off: int = 0
    _last_wrist: np.ndarray | None = None

    def push(self, frame_no: int, lm_frame: dict) -> dict | None:
        lh = lm_frame["left_hand"]; rh = lm_frame["right_hand"]
        hands = (not np.isnan(lh[0, 0])) or (not np.isnan(rh[0, 0]))
        wrists = np.concatenate([lh[0, :2], rh[0, :2]])
        moving = True
        if self._last_wrist is not None:
            d = np.nanmax(np.abs(wrists - self._last_wrist)) if not np.all(np.isnan(wrists - self._last_wrist)) else 0.0
            moving = bool(d > self.still_thresh)
        self._last_wrist = wrists
        item = (frame_no, lm_frame)
        if not self._active:
            self._pre = (self._pre + [item])[-self.preroll:]
            self._on = self._on + 1 if hands else 0
            if self._on >= self.start_frames:
                self._active, self._buf, self._off = True, list(self._pre), 0
            return None
        self._buf.append(item)
        self._off = self._off + 1 if (not hands or not moving) else 0
        if self._off >= self.end_frames or len(self._buf) >= self.max_frames:
            seg = self._buf[: len(self._buf) - (self._off if self._off < len(self._buf) else 0)]
            self.reset()
            if len(seg) >= self.min_frames:
                return stack_frames(seg)
        return None

    def flush(self) -> dict | None:
        seg = self._buf
        self.reset()
        return stack_frames(seg) if len(seg) >= self.min_frames else None

    def reset(self) -> None:
        self._buf, self._pre, self._active, self._on, self._off = [], [], False, 0, 0

    @property
    def active(self) -> bool:
        return self._active


def stack_frames(items) -> dict:
    frames = np.array([f for f, _ in items])
    lm = {k: np.stack([d[k] for _, d in items]) for k in items[0][1]}
    return {"frames": frames, "lm": lm}
