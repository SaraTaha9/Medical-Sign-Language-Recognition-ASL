#!/usr/bin/env python3
"""Classical landmark baselines (scikit-learn) on the 10 core medical glosses.

Same fixed train/validation/test split as the partner's RGB baseline. Gives a
non-deep reference point (and a majority-class reference) for the report.

    python baseline_classical.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asl_med import features as F
from asl_med.paths import LANDMARKS_STABILIZED_DIR, OUTPUT_ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stabilized-dir", type=Path, default=LANDMARKS_STABILIZED_DIR)
    ap.add_argument("--out", type=Path, default=OUTPUT_ROOT / "experiments" / "classical_baseline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = F.load_split(args.stabilized_dir)
    classes = list(F.CORE_CLASSES)
    c2i = {c: i for i, c in enumerate(classes)}

    def xy(split):
        x = np.stack([F.pooled_stats(F.resample(s.frames)) for s in data[split]])
        y = np.array([c2i[s.label] for s in data[split]])
        return x, y

    xtr, ytr = xy("train"); xva, yva = xy("validation"); xte, yte = xy("test")
    print(f"train/val/test = {len(ytr)}/{len(yva)}/{len(yte)}  features={xtr.shape[1]}")

    maj = np.bincount(ytr).argmax()
    results = {
        "majority_class": {
            "accuracy": float(accuracy_score(yte, np.full_like(yte, maj))),
            "macro_f1": float(f1_score(yte, np.full_like(yte, maj), average="macro", zero_division=0)),
        }
    }
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=5, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=args.seed, n_jobs=-1),
    }
    for name, m in models.items():
        m.fit(xtr, ytr)
        r = {}
        for tag, (x, y) in {"validation": (xva, yva), "test": (xte, yte)}.items():
            p = m.predict(x)
            r[tag] = {
                "accuracy": float(accuracy_score(y, p)),
                "balanced_accuracy": float(balanced_accuracy_score(y, p)),
                "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            }
        results[name] = r
        print(f"{name:14s} val acc={r['validation']['accuracy']:.3f}  test acc={r['test']['accuracy']:.3f}  test macroF1={r['test']['macro_f1']:.3f}")
    print(f"majority       test acc={results['majority_class']['accuracy']:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print("saved", args.out / "results.json")


if __name__ == "__main__":
    main()
