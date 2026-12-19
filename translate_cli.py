#!/usr/bin/env python3
"""Command-line front-end for both translation directions.

  sign -> text : python translate_cli.py sign2text clip.mp4 [--segment]
  text -> sign : python translate_cli.py text2sign "I have a sore throat and a headache" -o out.mp4
  voice-> sign : python translate_cli.py speech2sign doctor.wav -o out.mp4
  list signs   : python translate_cli.py vocab
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from asl_med import features as F
from asl_med.medical_nlp import glosses_to_text, text_to_glosses
from asl_med.paths import OUTPUT_ROOT


def do_text2sign(text: str, out: Path, mode: str) -> int:
    from asl_med.sign_render import SignLibrary, render_sentence

    parsed = text_to_glosses(text)
    print("text      :", text)
    print("glosses   :", parsed.glosses or "(none)")
    if parsed.unknown:
        print("not covered by the vocabulary (ignored):", parsed.unknown)
    if parsed.negated:
        print("WARNING: negation detected - the sign output does not encode 'no/not'; confirm with the patient.")
    lib = SignLibrary()
    path, missing = render_sentence(parsed.glosses, out, lib, mode=mode)
    if missing:
        print("no sign clip available for:", missing)
    print("video     :", path)
    return 0


def do_sign2text(video: Path, ckpt: Path, segment: bool) -> int:
    from asl_med.inference import predict_video

    res = predict_video(video, ckpt_path=ckpt, segment=segment)
    print(f"hands tracked in {res.hand_detection_ratio:.0%} of frames")
    for p in res.predictions:
        top = ", ".join(f"{c} {s:.0%}" for c, s in p.top3)
        print(f"  frames {p.start_frame}-{p.end_frame}: {p.label} ({p.confidence:.0%})   top3: {top}")
    print("text:", glosses_to_text(res.glosses) or "(no sign recognised with enough confidence)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sign2text"); a.add_argument("video", type=Path)
    a.add_argument("--ckpt", type=Path, default=OUTPUT_ROOT / "experiments" / "landmark_tcn" / "best_model.pt")
    a.add_argument("--segment", action="store_true", help="split a multi-sign clip at hand-rest gaps")
    b = sub.add_parser("text2sign"); b.add_argument("text")
    b.add_argument("-o", "--out", type=Path, default=OUTPUT_ROOT / "demo" / "text2sign.mp4")
    b.add_argument("--mode", choices=["skeleton", "video"], default="skeleton")
    c = sub.add_parser("speech2sign"); c.add_argument("audio", type=Path)
    c.add_argument("-o", "--out", type=Path, default=OUTPUT_ROOT / "demo" / "speech2sign.mp4")
    c.add_argument("--mode", choices=["skeleton", "video"], default="skeleton")
    sub.add_parser("vocab")
    args = ap.parse_args()

    if args.cmd == "sign2text":
        return do_sign2text(args.video, args.ckpt, args.segment)
    if args.cmd == "text2sign":
        return do_text2sign(args.text, args.out, args.mode)
    if args.cmd == "speech2sign":
        from asl_med.speech import transcribe
        text = transcribe(args.audio)
        print("heard     :", text)
        return do_text2sign(text, args.out, args.mode)
    if args.cmd == "vocab":
        from asl_med.sign_render import SignLibrary
        print("Recognition (sign -> text), 10 glosses:", ", ".join(F.CORE_CLASSES))
        print("Generation  (text -> sign), %d glosses:" % len(SignLibrary().glosses()), ", ".join(SignLibrary().glosses()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
