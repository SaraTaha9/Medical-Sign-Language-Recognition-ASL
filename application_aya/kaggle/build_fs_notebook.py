"""Génère le notebook Kaggle d'entraînement de l'épellation (kaggle/notebook_fs/).

Le notebook embarque src/asl_med/fingerspell_model.py et kaggle/fs_train.py via %%writefile :
le code exécuté sur Kaggle est exactement celui du dépôt (et celui utilisé en inférence locale).

    python kaggle/build_fs_notebook.py --user PSEUDO [--hours 5] [--extra "--supplemental"]
    kaggle kernels push -p kaggle/notebook_fs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--name", default="asl-med-fingerspell")
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--kernel-source", default="")
    a = ap.parse_args()
    model_src = (ROOT / "src" / "asl_med" / "fingerspell_model.py").read_text(encoding="utf-8")
    train_src = (HERE / "fs_train.py").read_text(encoding="utf-8")
    cells = [
        cell("markdown", """
# ASL Medical Translator — épellation (fingerspelling), CTC sur GPU
Input : compétition **asl-fingerspelling** (règlement accepté). Accélérateur GPU. Validation/test sur des signeurs non vus.
Sorties : `export/fs_model.pt`, `export/fs_model_card.json`, `export/fs_log.json`.
"""),
        cell("code", "!nvidia-smi -L || echo 'PAS DE GPU'"),
        cell("code", "%%writefile /kaggle/working/fingerspell_model.py\n" + model_src),
        cell("code", "%%writefile /kaggle/working/fs_train.py\n" + train_src),
        cell("code", f"!python /kaggle/working/fs_train.py --time-budget-h {a.hours} {a.extra} 2>&1 | tee /kaggle/working/fs_train.log".strip()),
    ]
    out = HERE / "notebook_fs"
    out.mkdir(exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (out / f"{a.name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"{a.user}/{a.name}", "title": a.name, "code_file": f"{a.name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "competition_sources": ["asl-fingerspelling"], "dataset_sources": [],
            "kernel_sources": [a.kernel_source] if a.kernel_source else []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("notebook :", out)


if __name__ == "__main__":
    main()
