#!/usr/bin/env python3
"""Fit a temperature on the VALIDATION set so that softmax confidences are honest.

    python calibrate_model.py --model tcn

Writes outputs/experiments/landmark_<model>/temperature.json (used automatically by
inference) and calibration.json with ECE before/after on the TEST set.
Temperature scaling does not change which class is predicted, only how confident it sounds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import torch

from asl_med import features as F
from asl_med.inference import load_model
from asl_med.paths import LANDMARKS_STABILIZED_DIR, OUTPUT_ROOT


def logits_for(model, classes, t, seqs):
    c2i = {c: i for i, c in enumerate(classes)}
    x = torch.from_numpy(np.stack([F.add_velocity(F.resample(s.frames, t)) for s in seqs]).astype(np.float32))
    with torch.no_grad():
        return model(x), torch.tensor([c2i[s.label] for s in seqs])


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tcn")
    ap.add_argument("--stabilized-dir", type=Path, default=LANDMARKS_STABILIZED_DIR)
    args = ap.parse_args()
    d = OUTPUT_ROOT / "experiments" / f"landmark_{args.model}"
    model, classes, t = load_model(d / "best_model.pt")
    model.temperature = 1.0
    data = F.load_split(args.stabilized_dir, classes)
    lv, yv = logits_for(model, classes, t, data["validation"])
    lt, yt = logits_for(model, classes, t, data["test"])

    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad(); loss = nll(lv / log_t.exp(), yv); loss.backward(); return loss
    opt.step(closure)
    T = float(log_t.exp())
    res = {"temperature": T, "n_val": len(yv), "n_test": len(yt)}
    for name, temp in (("before", 1.0), ("after", T)):
        p = torch.softmax(lt / temp, 1).numpy()
        res[name] = {"test_nll": float(nll(lt / temp, yt)), "test_ece": ece(p, yt.numpy()),
                     "mean_confidence": float(p.max(1).mean()), "accuracy": float((p.argmax(1) == yt.numpy()).mean())}
    (d / "temperature.json").write_text(json.dumps({"temperature": T}))
    (d / "calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
