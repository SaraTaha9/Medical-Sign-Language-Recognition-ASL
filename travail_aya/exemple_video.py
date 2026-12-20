"""Reconnaît le signe ASL d'une vidéo (un seul signe par vidéo).

Utilisation :  python exemple_video.py chemin/vers/video.mp4
"""

import sys

from asl_kit import Recognizer, extract_video

if len(sys.argv) != 2:
    sys.exit("Utilisation : python exemple_video.py chemin/vers/video.mp4")

reco = Recognizer()                      # charge modele/asl_model.pt
frames, lm = extract_video(sys.argv[1])  # landmarks MediaPipe Holistic
res = reco.predict_landmarks(frames, lm, topk=5)

if not res["ok"]:
    sys.exit(f"Pas de prédiction : {res['reason']}")
print(f"{res['n_frames']} images analysées")
for i, t in enumerate(res["top"], 1):
    print(f"{i}. {t['gloss']:<15} {t['p']:.1%}")
