"""Génère le notebook Kaggle autonome (kaggle/notebook/asl-med-train.ipynb) + métadonnées API.

Le notebook embarque asl_train.py via %%writefile : une seule source de vérité (ce fichier),
et le notebook versionné sur Kaggle contient exactement le code exécuté.

    python kaggle/build_notebook.py --user VOTRE_PSEUDO_KAGGLE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="KAGGLE_USERNAME")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--name", default="asl-med-train")
    ap.add_argument("--extra", default="", help="arguments supplémentaires pour asl_train.py")
    ap.add_argument("--kernel-source", default="", help="sortie d'un notebook précédent à attacher (cache, reprise)")
    a = ap.parse_args()

    script = (HERE / "asl_train.py").read_text(encoding="utf-8")
    cells = [
        md("""
# ASL Medical Translator — entraînement GPU

* **Inputs requis** : compétition `asl-signs` (accepter le règlement) + dataset privé `asl-med-holistic`.
* **Accélérateur** : GPU T4 x2 ou P100. **Internet** : non requis.
* Lancer avec **Save Version → Save & Run All (Commit)** : l'exécution continue navigateur fermé.
* **Reprise** : si une version est interrompue, créer une nouvelle version en ajoutant la *sortie
  de la version précédente* comme Input (Add Input → Your Work → ce notebook). Le script retrouve
  `runs/<archi>/last.pt` et le cache de features et repart de la dernière époque.
* Résultat : `export/asl_model.pt`, `export/model_card.json`, `comparison.json` (onglet Output).
"""),
        code("""
!nvidia-smi -L || echo "PAS DE GPU : Settings > Accelerator > GPU"
import os
for root in sorted(os.listdir('/kaggle/input')):
    print(root, os.listdir(os.path.join('/kaggle/input', root))[:8])
"""),
        code("%%writefile /kaggle/working/asl_train.py\n" + script),
        code(f"!python /kaggle/working/asl_train.py --epochs {a.epochs} {a.extra}".strip()),
        code("""
import json, os
p = '/kaggle/working/export/model_card.json'
print(json.dumps(json.load(open(p))['comparison'], indent=2) if os.path.exists(p) else 'Pas encore d\\'export (entraînement incomplet : relancer pour reprendre).')
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / ("notebook" if a.name == "asl-med-train" else f"notebook_{a.name}")
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {
        "id": f"{a.user}/{a.name}",
        "title": a.name,
        "code_file": f"{a.name}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": ["asl-signs"],
        "dataset_sources": [f"{a.user}/asl-med-holistic"],
        "kernel_sources": [a.kernel_source] if a.kernel_source else [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ds_meta = HERE.parent / "kaggle_upload" / "asl-med-holistic" / "dataset-metadata.json"
    if ds_meta.exists():
        d = json.loads(ds_meta.read_text(encoding="utf-8"))
        d["id"] = f"{a.user}/asl-med-holistic"
        ds_meta.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print("Notebook :", out / f"{a.name}.ipynb")


if __name__ == "__main__":
    main()
