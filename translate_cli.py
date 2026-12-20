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


def do_text2sign(text: str, out: Path, mode: str, use_llm: bool = True) -> int:
    from asl_med import fingerspelling as fs
    from asl_med import llm
    from asl_med.sign_render import SignLibrary, render_sentence

    lib = SignLibrary()
    plan = llm.plan_signs(text, lib.glosses(), use_llm=use_llm)
    spell = fs.available()
    print("text      :", text)
    print("planned by:", f"LLM ({llm.last_provider()})" if plan.used_llm else "rule-based")
    print("sequence  :", plan.describe(spell=spell) or "(none)")
    for w in plan.warnings:
        print("note      :", w)
    if plan.unmappable and not spell:
        print("no sign (fingerspelling library not built):", plan.unmappable)
    if plan.negated:
        print("WARNING: negation detected - the sign output does not encode 'no/not'; confirm with the patient.")
    path, missing = render_sentence(plan.render_items(spell=spell), out, lib, mode=mode)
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
    d = sub.add_parser("sign2sentence", help="recording with one or several signs -> LLM sentence + confidence")
    d.add_argument("video", type=Path)
    d.add_argument("--context", default="", help="e.g. the doctor's last question")
    d.add_argument("--no-llm", action="store_true")
    d.add_argument("--min-rest", type=int, default=10, help="frames without hands that separate two signs")
    d.add_argument("--ckpt", type=Path, default=OUTPUT_ROOT / "experiments" / "landmark_tcn" / "best_model.pt")
    sub.add_parser("llm-test", help="check the LLM connection and print how to fix problems")
    sub.add_parser("vocab")
    args = ap.parse_args()
    for attr in ("video", "audio"):
        f = getattr(args, attr, None)
        if f is not None and not Path(f).is_file():
            raise SystemExit(f"error: file not found: {f}\n(use a real video, e.g. data/dataset_Aya_ASL/videos/AYA000009.mp4, "
                             "or any clip you recorded with your phone/webcam)")

    if args.cmd == "sign2text":
        return do_sign2text(args.video, args.ckpt, args.segment)
    if args.cmd == "llm-test":
        from asl_med import llm
        ok, msg = llm.diagnose()
        print(msg)
        return 0 if ok else 1
    if args.cmd == "sign2sentence":
        from asl_med.live import process_recording
        r = process_recording(args.video, suffix=args.video.suffix, ckpt_path=args.ckpt, min_rest=args.min_rest,
                              use_llm=not args.no_llm, context=args.context)
        print(f"hands tracked in {r.hand_detection_ratio:.0%} of frames; {len(r.observations)} sign segment(s)")
        for o in r.observations:
            top = ", ".join(f"{c} {s:.0%}" for c, s in o["top3"])
            print(f"  frames {o['start_frame']}-{o['end_frame']}: {o['label']} ({o['confidence']:.0%})   top3: {top}")
        print("sentence    :", r.sentence.sentence)
        for a in r.sentence.alternatives:
            print("  alternative:", a)
        if r.sentence.clarifying_question:
            print("ask patient :", r.sentence.clarifying_question)
        for w in r.sentence.warnings:
            print("note        :", w)
        c = r.confidence
        llmc = "n/a" if c.reasoning is None else f"{c.reasoning:.0%}"
        print(f"confidence  : {c.level} (recognition mean {c.recognition_mean:.0%}, weakest {c.recognition_min:.0%}, "
              f"LLM {llmc}) - {c.why}")
        print("CONFIRM WITH PATIENT" if c.needs_confirmation else "high confidence (still confirm critical facts)")
        return 0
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
