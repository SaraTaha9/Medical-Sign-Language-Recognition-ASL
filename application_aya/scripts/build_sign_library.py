"""Construit la bibliothèque de signes de l'avatar : 1 enregistrement RÉEL par signe.

Sources, par priorité :
  1. models/kaggle/sign_library_gislr.npz : export Kaggle, 250 signes GISLR
     (choisis par visibilité des mains x probabilité du modèle) ;
  2. parquets GISLR présents dans le cache kagglehub local (sous-ensemble) ;
  3. vidéos médicales ré-extraites (outputs/holistic_medical/raw), split TRAIN uniquement.

Critère local : part de frames avec au moins une main visible, puis durée proche de la médiane.
Sortie : assets/sign_library/library.npz (T, 543, 3) float16 par gloss + library.json (provenance).
Ordre des points : face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542 (ordre GISLR).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from asl_med.holistic import load_gislr_parquet

OUT = ROOT / "assets" / "sign_library"
KAGGLE_LIB = ROOT / "models" / "kaggle" / "sign_library_gislr.npz"
GISLR_CACHE = Path.home() / ".cache" / "kagglehub" / "competitions" / "asl-signs"
MED_RAW = ROOT / "outputs" / "holistic_medical" / "raw"
MERGE = {"SICK": "sick"}


def to_543(lm: dict) -> np.ndarray:
    return np.concatenate([lm["face"], lm["left_hand"], lm["pose"], lm["right_hand"]], 1).astype(np.float16)


def hand_presence(lm: dict) -> float:
    h = (~np.isnan(lm["left_hand"][:, 0, 0])) | (~np.isnan(lm["right_hand"][:, 0, 0]))
    return float(h.mean()) if len(h) else 0.0


HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20)]


ASPECTS = np.arange(0.40, 2.01, 0.02)


def aspect_curve(lm: dict):
    """Courbe de non-rigidité des os de la main selon le rapport largeur/hauteur testé.

    x et y étant normalisés séparément, le bon rapport rend la longueur des os la plus
    constante (z est à l'échelle de x, convention MediaPipe). Une courbe par clip est
    bruitée : on additionne les courbes de plusieurs clips du même signeur (même appareil).
    Validation sur 60 vidéos 640x480 (vrai 1,333) : estimation agrégée 1,32."""
    hands = [h[~np.isnan(h[:, 0, 0])] for h in (lm["left_hand"], lm["right_hand"])]
    hands = [h for h in hands if len(h) >= 5]
    if not hands:
        return None
    out = []
    for a in ASPECTS:
        cvs = []
        for h in hands:
            for i, j in HAND_BONES:
                d = h[:, j] - h[:, i]
                L = np.sqrt((d[:, 0] * a) ** 2 + d[:, 1] ** 2 + (d[:, 2] * a) ** 2)
                cvs.append(L.std() / max(L.mean(), 1e-6))
        out.append(np.mean(cvs))
    c = np.array(out)
    return c / c.min()


def pooled_aspect(curves) -> float | None:
    curves = [c for c in curves if c is not None]
    return round(float(ASPECTS[np.sum(curves, 0).argmin()]), 2) if curves else None


def right_dominant(lm: dict) -> bool:
    return (~np.isnan(lm["right_hand"][:, 0, 0])).sum() >= (~np.isnan(lm["left_hand"][:, 0, 0])).sum()


def pick(cands):
    """cands : liste de (presence, n_frames, payload). Signeur main droite si possible (avatar
    cohérent ; les clips ne sont jamais retournés en miroir), mains visibles, puis durée médiane."""
    if not cands:
        return None
    rd = [c for c in cands if right_dominant(c[2][1])]
    cands = rd or cands
    med = np.median([c[1] for c in cands])
    best_p = max(c[0] for c in cands)
    pool = [c for c in cands if c[0] >= best_p - 0.1]
    return min(pool, key=lambda c: abs(c[1] - med))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {}

    if KAGGLE_LIB.exists():
        z = np.load(KAGGLE_LIB)
        info = json.loads(KAGGLE_LIB.with_suffix(".json").read_text())["signs"]
        for g in z.files:
            arrays[g] = z[g]
            meta[g] = info.get(g, {}) | {"origin": "kaggle_export"}
            meta[g]["_curve"] = aspect_curve({"left_hand": z[g][:, 468:489].astype(np.float32),
                                              "right_hand": z[g][:, 522:543].astype(np.float32)})
            meta[g]["_group"] = Path(meta[g].get("file", "x/unknown/x")).parent.name
        groups: dict[str, list] = {}
        for g in z.files:
            groups.setdefault(meta[g]["_group"], []).append(meta[g]["_curve"])
        glob_a = pooled_aspect([c for v in groups.values() for c in v])
        for g in z.files:
            grp = meta[g].pop("_group"); meta[g].pop("_curve")
            n = len(groups[grp])
            meta[g]["aspect"] = pooled_aspect(groups[grp]) if n >= 5 else glob_a
            meta[g]["aspect_method"] = f"rigidité des os de la main ({'signeur ' + grp + ', ' + str(n) + ' clips' if n >= 5 else 'global'})"
        print(f"Export Kaggle : {len(z.files)} signes")

    if (GISLR_CACHE / "train.csv").exists():
        df = pd.read_csv(GISLR_CACHE / "train.csv")
        df = df[df["path"].map(lambda p: (GISLR_CACHE / p).exists())]
        df = df[~df["sign"].isin(arrays)]
        curves_by_pid: dict[int, list] = {}
        for sign, sub in df.groupby("sign"):
            cands = []
            for r in sub.itertuples():
                try:
                    frames, lm = load_gislr_parquet(GISLR_CACHE / r.path)
                except Exception:  # noqa: BLE001
                    continue
                cands.append((hand_presence(lm), len(frames), (r, lm)))
                curves_by_pid.setdefault(int(r.participant_id), []).append(aspect_curve(lm))
            c = pick(cands)
            if c:
                r, lm = c[2]
                arrays[sign] = to_543(lm)
                meta[sign] = {"origin": "gislr_local_cache", "source": "GISLR asl-signs", "file": r.path,
                              "participant_id": int(r.participant_id), "split_note": "clip GISLR (train.csv)",
                              "hand_presence": round(c[0], 3), "n_frames": int(c[1]), "candidates": len(cands),
                              "dominant_hand": "droite" if right_dominant(lm) else "gauche"}
        for g, mm in meta.items():
            if mm["origin"] == "gislr_local_cache":
                pid = mm["participant_id"]
                mm["aspect"] = pooled_aspect(curves_by_pid.get(pid, []))
                mm["aspect_method"] = f"rigidité des os de la main, {len(curves_by_pid.get(pid, []))} clips du signeur {pid}"
        print(f"Cache GISLR local : {len([m for m in meta.values() if m['origin'] == 'gislr_local_cache'])} signes")

    if MED_RAW.exists():
        m = pd.read_csv(ROOT / "data" / "dataset_Aya_ASL" / "annotations" / "split_manifest.csv")
        m = m[(m["training_split"] == "train") & (m["media_status"] == "present")].drop_duplicates("asset_id")
        sizes = pd.read_csv(ROOT / "data" / "dataset_Aya_ASL" / "annotations" / "assets.csv").set_index("asset_id")
        for label, sub in m.groupby("canonical_label"):
            g = MERGE.get(label, label)
            if g in arrays:
                continue
            cands = []
            for aid in sub["asset_id"]:
                p = MED_RAW / f"{aid}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                lm = {k: z[k] for k in ("face", "pose", "left_hand", "right_hand")}
                if len(z["frames"]) < 8:
                    continue
                cands.append((hand_presence(lm), len(z["frames"]), (aid, lm)))
            if len(cands) < 3:  # trop peu d'exemples pour choisir un clip fiable
                continue
            c = pick(cands)
            aid, lm = c[2]
            arrays[g] = to_543(lm)
            meta[g] = {"origin": "medical_holistic", "source": "data/dataset_Aya_ASL", "asset_id": aid,
                       "hand_presence": round(c[0], 3), "n_frames": int(c[1]), "candidates": len(cands),
                       "dominant_hand": "droite" if right_dominant(lm) else "gauche",
                       "aspect": round(float(sizes.loc[aid, "width"]) / float(sizes.loc[aid, "height"]), 4),
                       "aspect_method": "dimensions de la vidéo"}
        print(f"Médical : {len([m for m in meta.values() if m['origin'] == 'medical_holistic'])} signes")

    np.savez_compressed(OUT / "library.npz", **arrays)
    (OUT / "library.json").write_text(json.dumps({
        "layout": "face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542 ; x,y,z normalisés image",
        "signs": meta}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Total : {len(arrays)} signes -> {OUT / 'library.npz'}")


if __name__ == "__main__":
    main()
