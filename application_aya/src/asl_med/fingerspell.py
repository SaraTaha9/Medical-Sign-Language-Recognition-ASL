"""Inférence locale (CPU) du modèle d'épellation entraîné sur Kaggle (models/fingerspell/fs_model.pt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fingerspell_model as fm

DEFAULT = Path(__file__).resolve().parents[2] / "models" / "fingerspell" / "fs_model.pt"


class Fingerspeller:
    def __init__(self, path: Path | None = None):
        import torch

        self.path = Path(path or DEFAULT)
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        self.chars = ck["chars"]
        self.model = fm.build_model(cfg["n_classes"], d=cfg["d"], n_blocks=cfg["n_blocks"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.meta = {"epoch": ck.get("epoch"), "val": ck.get("val"), "metrics": ck.get("metrics"), "path": str(self.path)}

    def info(self) -> dict:
        return self.meta

    def predict_landmarks(self, lm: dict, topk: int = 3) -> dict:
        import torch

        raw = fm.raw_from_landmarks(lm)
        if raw is None or len(raw) < 4:
            return {"ok": False, "reason": "Main non détectée : épeler face caméra, main dans le cadre"}
        x = fm.resample(fm.features(raw))
        with torch.no_grad():
            lp = self.model(torch.from_numpy(x)[None], torch.ones(1, len(x), dtype=torch.bool))[0]
            lp = lp.float().log_softmax(-1).numpy()
        beams = fm.beam_decode(lp, self.chars, topk=topk)
        top = [{"text": t, "p": float(p)} for t, p, _ in beams if t]
        if not top:
            return {"ok": False, "reason": "Aucune lettre décodée"}
        return {"ok": True, "top": top, "greedy": fm.greedy_decode(lp, self.chars), "frames_hand": int(len(raw))}
