"""Ré-extrait les vidéos médicales locales avec MediaPipe Holistic (format GISLR).

Pourquoi : le vocabulaire quotidien (Kaggle asl-signs / GISLR) a été extrait avec
Holistic. Pour entraîner UN modèle commun et utiliser la MÊME extraction en direct
dans l'application, les vidéos médicales doivent passer par le même extracteur.

* Ne modifie ni les vidéos, ni les annotations, ni outputs/landmarks_full.
* Reprise automatique : une vidéo déjà extraite (fichier .npz présent) est sautée.
* Sorties :
    outputs/holistic_medical/raw/<asset_id>.npz      landmarks bruts (T, n, 3)
    outputs/holistic_medical/extraction_log.csv      statut par vidéo
    kaggle_upload/asl-med-holistic/medical_positions.npz   positions compactes pour Kaggle

Usage (env conda asl-med) :
    D:/conda_envs/asl-med/python.exe scripts/extract_holistic_medical.py
    D:/conda_envs/asl-med/python.exe scripts/extract_holistic_medical.py --pack-only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from asl_med.holistic import (HolisticExtractor, N_POS, T_MAX, extract_video,
                              positions_from_landmarks)

DATASET = ROOT / "data" / "dataset_Aya_ASL"
RAW_DIR = ROOT / "outputs" / "holistic_medical" / "raw"
LOG = ROOT / "outputs" / "holistic_medical" / "extraction_log.csv"
PACK_DIR = ROOT / "kaggle_upload" / "asl-med-holistic"


def eligible_rows() -> pd.DataFrame:
    m = pd.read_csv(DATASET / "annotations" / "split_manifest.csv")
    a = pd.read_csv(DATASET / "annotations" / "assets.csv")
    m = m[(m["media_status"] == "present") & (m["training_eligible"].astype(str).str.lower() == "true")]
    m = m.merge(a[["asset_id", "relative_path"]], on="asset_id", how="left")
    m = m.drop_duplicates("asset_id")
    return m[["asset_id", "canonical_label", "training_split", "group_id", "relative_path"]].reset_index(drop=True)


def extract_all(rows: pd.DataFrame) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in RAW_DIR.glob("*.npz")}
    todo = rows[~rows["asset_id"].isin(done)]
    print(f"{len(rows)} vidéos éligibles | déjà extraites {len(done)} | à faire {len(todo)}", flush=True)
    new_log = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f, HolisticExtractor() as ex:
        w = csv.writer(f)
        if new_log:
            w.writerow(["asset_id", "status", "frames", "left_ratio", "right_ratio", "seconds"])
        for i, r in enumerate(todo.itertuples(), 1):
            t0 = time.time()
            path = DATASET / str(r.relative_path)
            try:
                # Extracteur unique, réinitialisé (reset) avant chaque vidéo : clips indépendants,
                # sans la fuite mémoire d'une instance Holistic par vidéo.
                frames, lm = extract_video(path, ex)
                np.savez_compressed(RAW_DIR / f"{r.asset_id}.npz", frames=frames, **lm)
                T = len(frames)
                lr = float((~np.isnan(lm["left_hand"][:, :, 0]).all(1)).mean()) if T else 0.0
                rr = float((~np.isnan(lm["right_hand"][:, :, 0]).all(1)).mean()) if T else 0.0
                w.writerow([r.asset_id, "ok", T, f"{lr:.3f}", f"{rr:.3f}", f"{time.time()-t0:.1f}"])
            except Exception as e:  # noqa: BLE001 - journalisé, on continue
                w.writerow([r.asset_id, f"erreur:{type(e).__name__}:{str(e)[:80]}", 0, 0, 0, f"{time.time()-t0:.1f}"])
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


def pack(rows: pd.DataFrame) -> None:
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    pos_l, gap_l, len_l, lab, split, aid, grp = [], [], [], [], [], [], []
    dropped: dict[str, int] = {}
    for r in rows.itertuples():
        p = RAW_DIR / f"{r.asset_id}.npz"
        if not p.exists():
            dropped["non_extrait"] = dropped.get("non_extrait", 0) + 1
            continue
        z = np.load(p)
        lm = {k: z[k] for k in ("face", "pose", "left_hand", "right_hand")}
        res, why = positions_from_landmarks(z["frames"], lm, t_max=T_MAX)
        if res is None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        pos, gap, _info = res
        P = np.full((T_MAX, N_POS), np.nan, np.float16)
        G = np.zeros(T_MAX, np.float32)
        P[: len(pos)] = pos
        G[: len(gap)] = gap
        pos_l.append(P); gap_l.append(G); len_l.append(len(pos))
        lab.append(r.canonical_label); split.append(r.training_split); aid.append(r.asset_id); grp.append(r.group_id)
    np.savez_compressed(PACK_DIR / "medical_positions.npz", pos=np.stack(pos_l), gap=np.stack(gap_l),
                        lengths=np.array(len_l), label=np.array(lab), split=np.array(split),
                        asset_id=np.array(aid), group_id=np.array(grp))
    summary = {
        "n_clips": len(lab), "dropped": dropped,
        "per_label_split": pd.crosstab(pd.Series(lab, name="label"), pd.Series(split, name="split")).to_dict(),
        "extractor": "mediapipe.solutions.holistic model_complexity=1 (mediapipe 0.10.21)",
        "source": "data/dataset_Aya_ASL (WLASL, MS-ASL subsets, akasheroor/American-Sign-Language-Dataset)",
    }
    (PACK_DIR / "medical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (PACK_DIR / "dataset-metadata.json").write_text(json.dumps({
        "title": "asl-med-holistic", "id": "KAGGLE_USERNAME/asl-med-holistic",
        "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")
    print(f"Pack : {len(lab)} clips -> {PACK_DIR / 'medical_positions.npz'} | écartés {dropped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="n'extraire que N vidéos (test)")
    a = ap.parse_args()
    rows = eligible_rows()
    if not a.pack_only:
        extract_all(rows.head(a.limit) if a.limit else rows)
    pack(rows)


if __name__ == "__main__":
    main()
