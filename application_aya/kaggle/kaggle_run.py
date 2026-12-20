"""Automatise le cycle Kaggle : dataset médical -> notebook GPU -> suivi -> récupération du modèle.

Prérequis (action utilisateur) : C:\\Users\\<toi>\\.kaggle\\kaggle.json (Kaggle → Settings → API → Create New Token),
compte vérifié par téléphone, règlement de la compétition asl-signs accepté.

    D:/conda_envs/asl-med/python.exe kaggle/kaggle_run.py push   --user PSEUDO   # dataset + notebook
    D:/conda_envs/asl-med/python.exe kaggle/kaggle_run.py status --user PSEUDO
    D:/conda_envs/asl-med/python.exe kaggle/kaggle_run.py fetch  --user PSEUDO   # -> models/kaggle/
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(Path(sys.executable).parent / "Scripts" / "kaggle.exe") if sys.platform == "win32" else "kaggle"
DS_DIR = ROOT / "kaggle_upload" / "asl-med-holistic"
NB_DIR = ROOT / "kaggle" / "notebook"


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    print(">", "kaggle", " ".join(args), flush=True)
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout.strip()); print(r.stderr.strip(), file=sys.stderr)
    if check and r.returncode != 0:
        sys.exit(r.returncode)
    return r


def push(user: str, epochs: int, name: str = "asl-med-train", extra: str = "", kernel_source: str = "",
         skip_dataset: bool = False) -> None:
    cmd = [sys.executable, str(ROOT / "kaggle" / "build_notebook.py"), "--user", user, "--epochs", str(epochs), "--name", name]
    if extra:
        cmd += ["--extra=" + extra]
    if kernel_source:
        cmd += ["--kernel-source", kernel_source]
    subprocess.run(cmd, check=True)
    nb_dir = ROOT / "kaggle" / ("notebook" if name == "asl-med-train" else f"notebook_{name}")
    if skip_dataset:
        run("kernels", "push", "-p", str(nb_dir))
        return
    if not (DS_DIR / "medical_positions.npz").exists():
        sys.exit("medical_positions.npz absent : lancer scripts/extract_holistic_medical.py d'abord.")
    r = run("datasets", "create", "-p", str(DS_DIR), check=False)
    if r.returncode != 0 or "already" in (r.stdout + r.stderr).lower():
        run("datasets", "version", "-p", str(DS_DIR), "-m", "mise à jour medical_positions")
    print("Le dataset peut mettre 1 à 2 min à être prêt avant le push du notebook.")
    run("kernels", "push", "-p", str(nb_dir))


def status(user: str, name: str = "asl-med-train") -> None:
    run("kernels", "status", f"{user}/{name}")


def fetch(user: str, name: str = "asl-med-train", install: bool = True) -> None:
    out = ROOT / "outputs" / "kaggle_runs" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    run("kernels", "output", f"{user}/{name}", "-p", str(out))
    exp = next(out.rglob("asl_model.pt"), None)
    if not exp:
        sys.exit("Pas encore de asl_model.pt dans la sortie (entraînement en cours ou interrompu : relancer push pour reprendre).")
    dst = ROOT / "models" / ("kaggle" if install else f"kaggle_{name}")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("asl_model.pt", "model_card.json", "sign_library_gislr.npz", "sign_library_gislr.json"):
        src = next(out.rglob(name), None)
        if src:
            shutil.copy(src, dst / name)
            print("copié :", dst / name)
    comp = next(iter(sorted(out.glob("comparison*.json"))), None)
    if comp:
        shutil.copy(comp, dst / "comparison.json")
        card = json.loads((dst / "model_card.json").read_text())
        print(json.dumps(card.get("comparison", {}), indent=2))
    print("Ensuite : python scripts/build_sign_library.py, puis redémarrer l'application.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "fetch"])
    ap.add_argument("--user", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--name", default="asl-med-train")
    ap.add_argument("--extra", default="")
    ap.add_argument("--kernel-source", default="")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--no-install", action="store_true", help="fetch dans models/kaggle_<name> sans remplacer le modèle actif")
    a = ap.parse_args()
    {"push": lambda: push(a.user, a.epochs, a.name, a.extra, a.kernel_source, a.skip_dataset),
     "status": lambda: status(a.user, a.name),
     "fetch": lambda: fetch(a.user, a.name, not a.no_install)}[a.action]()


if __name__ == "__main__":
    main()
