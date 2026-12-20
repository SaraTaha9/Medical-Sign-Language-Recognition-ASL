"""Test de bout en bout du chemin caméra de l'application, sans webcam.

Rejoue des vidéos du split de TEST (jamais vues à l'entraînement) frame par frame dans
le WebSocket /ws/stream, avec le même protocole que le navigateur (horodatage float64 ms +
JPEG 480x360), puis compare le signe renvoyé au label annoté. Teste aussi /api/recognize
(mode enregistrement), /api/gloss2en, /api/en2asl, /api/sign et /api/history.

    D:/conda_envs/asl-med/python.exe scripts/e2e_stream_test.py --n 20
(le serveur doit tourner sur http://127.0.0.1:8000)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import requests
import websockets

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "dataset_Aya_ASL"
BASE = "127.0.0.1:8000"
MERGE = {"SICK": "sick"}


def frames_jpeg(path: Path, fps: float):
    cap = cv2.VideoCapture(str(path))
    out, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        bgr = cv2.resize(bgr, (480, 360))
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        out.append((i * 1000.0 / fps, buf.tobytes()))
        i += 1
    cap.release()
    return out


async def stream_clip(frames):
    """Envoie les frames puis 0,6 s de « mains baissées » simulées par la commande flush."""
    signs = []
    async with websockets.connect(f"ws://{BASE}/ws/stream", max_size=2**24) as ws:
        for t, jpg in frames:
            await ws.send(struct.pack("<d", t) + jpg)
            while True:  # attendre l'accusé de la frame (contrôle de flux), en collectant les signes
                msg = json.loads(await ws.recv())
                if msg["type"] == "sign":
                    signs.append(msg)
                elif msg["type"] == "frame":
                    break
                elif msg["type"] == "error":
                    raise RuntimeError(msg["reason"])
        await ws.send(json.dumps({"cmd": "flush"}))
        try:
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                if msg["type"] == "sign":
                    signs.append(msg)
        except asyncio.TimeoutError:
            pass
    return signs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()

    st = requests.get(f"http://{BASE}/api/status", timeout=120).json()
    assert st["model"], st.get("model_error")
    classes = set(st["model"]["classes"])
    print(f"Modèle {st['model']['origin']} {st['model']['arch']} ({len(classes)} classes)")

    m = pd.read_csv(DATASET / "annotations" / "split_manifest.csv")
    assets = pd.read_csv(DATASET / "annotations" / "assets.csv").set_index("asset_id")
    m = m[(m["training_split"] == "test") & (m["media_status"] == "present")].drop_duplicates("asset_id")
    m["gloss"] = m["canonical_label"].map(lambda s: MERGE.get(s, s))
    m = m[m["gloss"].isin(classes)]
    m = m.groupby("gloss").head(max(1, a.n // m["gloss"].nunique()))
    rows, t0 = [], time.time()
    for r in m.itertuples():
        path = DATASET / assets.loc[r.asset_id, "relative_path"]
        fps = float(assets.loc[r.asset_id, "fps"]) or 30.0
        frames = frames_jpeg(path, fps)
        signs = asyncio.run(stream_clip(frames))
        best = max((s for s in signs if s.get("ok")), key=lambda s: s["n_frames"], default=None)
        # mode enregistrement (HTTP) sur les mêmes images
        rec = requests.post(f"http://{BASE}/api/recognize", json={
            "frames": [base64.b64encode(j).decode() for _, j in frames], "t": [t for t, _ in frames]}, timeout=300).json()
        rows.append({"asset": r.asset_id, "truth": r.gloss, "stream_n_segments": len(signs),
                     "stream_pred": best["gloss"] if best else None, "stream_p": best["top"][0]["p"] if best else None,
                     "stream_top5": r.gloss in [t["gloss"] for t in best["top"]] if best else False,
                     "record_pred": rec.get("gloss"), "record_top5": r.gloss in [t["gloss"] for t in rec.get("top", [])],
                     "reason": None if best else (signs[0].get("reason") if signs else "aucun segment")})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "e2e" ; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"e2e_{st['model']['origin']}.csv", index=False)
    summary = {
        "model": st["model"]["origin"] + "/" + st["model"]["arch"], "n_clips": len(df),
        "stream_top1": float((df["stream_pred"] == df["truth"]).mean()),
        "stream_top5": float(df["stream_top5"].mean()),
        "stream_clips_with_segment": float(df["stream_pred"].notna().mean()),
        "record_top1": float((df["record_pred"] == df["truth"]).mean()),
        "record_top5": float(df["record_top5"].mean()),
        "seconds": round(time.time() - t0, 1),
    }
    # autres routes
    g = requests.post(f"http://{BASE}/api/gloss2en", json={"glosses": ["DOCTOR", "where"]}).json()
    e = requests.post(f"http://{BASE}/api/en2asl", json={"text": "Do you need medicine?"}).json()
    s0 = next((x["gloss"] for x in e["animations"] if x["available"]), None)
    sg = requests.get(f"http://{BASE}/api/sign/{s0}").json() if s0 else {}
    # L'historique exige la connexion d'un médecin : sans session, la route doit refuser (401).
    h = requests.post(f"http://{BASE}/api/history", json={"session": "e2e-test", "speaker": "patient",
                                                          "direction": "ASL → EN", "gloss": g["gloss"], "text": g["english"]})
    summary["routes"] = {"gloss2en": g["english"], "en2asl": e["glosses"], "sign_frames": len(sg.get("frames", [])),
                         "history_requires_login": h.status_code == 401}
    (out / f"e2e_{st['model']['origin']}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
