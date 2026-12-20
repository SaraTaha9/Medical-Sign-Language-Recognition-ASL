#!/usr/bin/env python3
"""One command that reproduces every number in the report.

    python run_all_experiments.py            # ~6 min on CPU, resumable
    python run_all_experiments.py --force    # retrain everything

1. classical landmark baselines (scikit-learn)
2. BiGRU and TCN, seeds 42/1/2 (seed 42 -> experiments/landmark_<model>, used by the app)
3. temperature calibration of the TCN confidences (calibrate_model.py)
4. SUMMARY.json / SUMMARY.md comparing everything incl. the partner's RGB baseline
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from asl_med.paths import LANDMARKS_STABILIZED_DIR, OUTPUT_ROOT  # noqa: E402

EXP = OUTPUT_ROOT / "experiments"
SEEDS = (42, 1, 2)


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def out_dir(model: str, seed: int) -> Path:
    return EXP / f"landmark_{model}" if seed == 42 else EXP / "seeds" / f"{model}_seed{seed}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    if args.force or not (EXP / "classical_baseline" / "results.json").exists():
        run([sys.executable, "baseline_classical.py"])
    for model in ("gru", "tcn"):
        for seed in SEEDS:
            d = out_dir(model, seed)
            if not args.force and (d / "evaluation.json").exists() and (d / "best_model.pt").exists():
                print("skip (done):", d)
                continue
            run([sys.executable, "train_landmark_model.py", "--model", model, "--seed", str(seed),
                 "--epochs", str(args.epochs), "--patience", "20", "--out", str(d)])

    run([sys.executable, "calibrate_model.py", "--model", "tcn"])  # honest confidences for the app (default model)

    table = []
    rgb = EXP / "video_baseline" / "evaluation.json"
    if rgb.exists():
        m = json.loads(rgb.read_text())["metrics"]
        table.append({"model": "RGB CNN+GRU (partner baseline, 10 glosses)", "test_accuracy": round(m["accuracy"], 3),
                      "test_macro_f1": round(m["macro_f1"], 3), "runs": "1 seed", "n_test": 70})
    cb = json.loads((EXP / "classical_baseline" / "results.json").read_text())
    table.append({"model": "Majority class", "test_accuracy": round(cb["majority_class"]["accuracy"], 3),
                  "test_macro_f1": round(cb["majority_class"]["macro_f1"], 3), "runs": "-", "n_test": 71})
    for name, label in (("logreg", "Landmarks + logistic regression"), ("svm_rbf", "Landmarks + SVM (RBF)"),
                        ("random_forest", "Landmarks + random forest")):
        table.append({"model": label, "test_accuracy": round(cb[name]["test"]["accuracy"], 3),
                      "test_macro_f1": round(cb[name]["test"]["macro_f1"], 3), "runs": "1 seed", "n_test": 71})
    for model, label in (("gru", "Landmarks + BiGRU-attention"), ("tcn", "Landmarks + temporal CNN (TCN)")):
        ev = [json.loads((out_dir(model, s) / "evaluation.json").read_text())["test"] for s in SEEDS]
        acc = [e["accuracy"] for e in ev]; f1 = [e["macro_f1"] for e in ev]
        table.append({"model": label, "test_accuracy": f"{np.mean(acc):.3f} ± {np.std(acc):.3f}",
                      "test_macro_f1": f"{np.mean(f1):.3f} ± {np.std(f1):.3f}", "runs": f"{len(SEEDS)} seeds", "n_test": 71})
    (EXP / "SUMMARY.json").write_text(json.dumps({"table": table}, indent=2))
    lines = ["| Model | Test accuracy | Test macro-F1 | Runs | Test clips |", "|---|---:|---:|---|---:|"]
    lines += [f"| {r['model']} | {r['test_accuracy']} | {r['test_macro_f1']} | {r['runs']} | {r['n_test']} |" for r in table]
    (EXP / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
