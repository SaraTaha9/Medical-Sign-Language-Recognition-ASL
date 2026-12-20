"""Bidirectional ASL medical translator - demo UI (v2: live webcam, LLM reasoning, fingerspelling).

    streamlit run app_streamlit.py --server.address 0.0.0.0 --server.port 8501

Camera and microphone are handled by the *browser*, so Docker needs no device access.
Optional LLM: set ANTHROPIC_API_KEY (or ASL_LLM_PROVIDER=ollama) before launching; without it
everything still works with the rule-based fallbacks.
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from asl_med import features as F
from asl_med import fingerspelling as fs
from asl_med import inference as I
from asl_med import live, llm
from asl_med.medical_nlp import glosses_to_text, text_to_glosses
from asl_med.paths import DATASET_ROOT, LANDMARKS_MANIFEST, OUTPUT_ROOT

st.set_page_config(page_title="ASL Medical Translator", page_icon="🩺", layout="wide")
st.title("🩺 ASL Medical Translator")
st.caption("Research prototype - isolated-sign recognition on a small medical vocabulary. "
           "Not a certified medical interpreter: confirm anything important with the patient or a human interpreter.")

EXP = OUTPUT_ROOT / "experiments"
webcam = components.declare_component("asl_webcam", path=str(Path(__file__).resolve().parent / "webcam_component"))


@st.cache_resource
def get_model(path: str):
    return I.load_model(path)


@st.cache_resource
def get_library():
    from asl_med.sign_render import SignLibrary
    return SignLibrary()


def ckpts() -> dict[str, Path]:
    return {p.parent.name: p for p in sorted(EXP.glob("landmark_*/best_model.pt"))}


with st.sidebar:
    st.header("Settings")
    available = ckpts()
    if not available:
        st.error("No trained model found. Run `python run_all_experiments.py` first.")
        st.stop()
    names = list(available)
    choice = st.selectbox("Recognition model", names, index=names.index("landmark_tcn") if "landmark_tcn" in names else 0)
    min_conf = st.slider("Minimum sign confidence", 0.2, 0.9, 0.5, 0.05,
                         help="Below this a sign is reported as UNCERTAIN instead of guessed.")
    min_rest = st.slider("Rest gap between signs (frames)", 4, 30, 10,
                         help="Frames without any hand that separate two signs (~30 frames = 1 s).")
    mode = st.radio("Sign rendering", ["skeleton", "video"], help="'video' replays dataset clips (research licence).")
    st.divider()
    llm_ok = llm.available()
    use_llm = st.toggle("LLM reasoning", value=llm_ok, disabled=not llm_ok)
    if llm_ok:
        st.caption(f"Provider: **{llm.provider()}**" + (f" (fallbacks: {', '.join(llm.candidates()[1:])})" if len(llm.candidates()) > 1 else ""))
        if st.button("Test LLM connection"):
            with st.spinner("Calling the LLM..."):
                ok, msg = llm.diagnose()
            (st.success if ok else st.error)(msg)
    else:
        st.caption("No LLM configured (set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `ASL_LLM_PROVIDER=ollama` and restart). "
                   "Rule-based fallbacks are used.")
    st.markdown("**Recognised signs (10):** " + ", ".join(F.CORE_CLASSES))


def show_interpretation(r: live.LiveResult) -> None:
    """Signs table + sentence + confidence panel (shared by the sign->text tabs)."""
    rows = [{"frames": f"{o['start_frame']}-{o['end_frame']}", "sign": o["label"],
             "confidence": f"{o['confidence']:.0%}",
             "alternatives": ", ".join(f"{c} {s:.0%}" for c, s in o["top3"][1:])} for o in r.observations]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    c = r.confidence
    badge = {"HIGH": st.success, "MEDIUM": st.warning, "LOW": st.error}[c.level]
    badge(f"Confidence: **{c.level}**  -  {c.why}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Recognition (mean)", f"{c.recognition_mean:.0%}")
    m2.metric("Weakest sign", f"{c.recognition_min:.0%}")
    m3.metric("LLM self-assessed", "n/a" if c.reasoning is None else f"{c.reasoning:.0%}")
    st.markdown(f"### 💬 {r.sentence.sentence}")
    for a in r.sentence.alternatives:
        st.caption("Alternative reading: " + a)
    if r.sentence.clarifying_question:
        st.info("Suggested question for the patient: " + r.sentence.clarifying_question)
    if r.sentence.corrected:
        st.warning("The LLM changed: " + ", ".join(f"{a} → {b}" for a, b in r.sentence.corrected))
    for w in r.sentence.warnings:
        st.caption("⚠ " + w)
    if r.sentence.reasoning:
        with st.expander("LLM reasoning"):
            st.write(r.sentence.reasoning)
    st.caption(f"Hands visible in {r.hand_detection_ratio:.0%} of frames. LLM confidence is self-reported and weaker "
               "evidence than the classifier's calibrated probabilities. Always confirm with the patient.")


tab1, tab_live, tab2, tab3 = st.tabs(["Patient → Doctor (clip)", "🎥 Live webcam (multi-sign)",
                                      "Doctor → Patient (text / voice → sign)", "Evaluation"])

# ---------------------------------------------------------------- sign -> text (single clip)
with tab1:
    src = st.radio("Video source", ["Held-out test example", "Upload a video"], horizontal=True)
    video_path: Path | None = None
    truth = None
    if src == "Upload a video":
        up = st.file_uploader("Short clip (mp4/mov/webm) with one or several signs", type=["mp4", "mov", "webm", "avi"])
        if up is not None:
            tmp = Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(up.read())
            video_path = tmp
    else:
        man = pd.read_csv(LANDMARKS_MANIFEST)
        man = man[(man.training_split == "test") & man.canonical_label.isin(F.CORE_CLASSES)]
        pick = st.selectbox("Test clip (never used for training or model selection)",
                            man.asset_id + "  -  true sign: " + man.canonical_label)
        aid = pick.split()[0]
        video_path = DATASET_ROOT / "videos" / f"{aid}.mp4"
        truth = man.set_index("asset_id").loc[aid, "canonical_label"]
    if video_path is not None and video_path.exists():
        st.video(str(video_path))
        ctx1 = st.text_input("Optional context for the LLM (e.g. the doctor's last question)", key="ctx1")
        if st.button("Translate sign → text", type="primary"):
            with st.spinner("Extracting landmarks, classifying, reasoning..."):
                model = get_model(str(available[choice]))
                try:
                    r = live.process_recording(video_path, suffix=video_path.suffix, ckpt_path=available[choice],
                                               min_conf=min_conf, min_rest=min_rest, use_llm=use_llm,
                                               context=ctx1, _model=model)
                except Exception as exc:
                    st.error(f"Could not process this video: {exc}")
                    st.stop()
            show_interpretation(r)
            if truth:
                st.write("Ground truth (single-sign test clip):", f"**{truth}**")
    elif video_path is not None:
        st.error(f"Video not found: {video_path}")

# ---------------------------------------------------------------- live webcam
with tab_live:
    st.markdown("**How to use:** enable the camera, press *Start*, sign one sign, **put your hands down for a moment**, "
                "sign the next one, then press *Stop*. Keep head, shoulders and hands in view with decent light. "
                "Signs are separated by the moments when no hand is visible.")
    payload = webcam(key="cam", default=None, max_seconds=20)
    ctx2 = st.text_input("Optional context for the LLM (e.g. 'Doctor asked: where does it hurt?')", key="ctx2")
    if payload and payload.get("id") != st.session_state.get("last_cam_id"):
        st.session_state["last_cam_id"] = payload["id"]
        suffix = ".mp4" if "mp4" in payload.get("mime", "") else ".webm"
        data = base64.b64decode(payload["b64"])
        st.caption(f"Received {payload['seconds']:.1f} s of video ({len(data)/1e6:.1f} MB).")
        with st.spinner("Detecting hands and signs..."):
            model = get_model(str(available[choice]))
            try:
                st.session_state["cam_result"] = live.process_recording(
                    data, suffix=suffix, ckpt_path=available[choice], min_conf=min_conf, min_rest=min_rest,
                    use_llm=use_llm, context=ctx2, _model=model)
                st.session_state["cam_error"] = None
            except Exception as exc:
                st.session_state["cam_result"], st.session_state["cam_error"] = None, str(exc)
    if st.session_state.get("cam_error"):
        st.error("Could not process the recording: " + st.session_state["cam_error"])
    if st.session_state.get("cam_result") is not None:
        show_interpretation(st.session_state["cam_result"])

# ---------------------------------------------------------------- text -> sign
with tab2:
    text = st.text_area("What the doctor says", "Do you have a headache? Are you dizzy? Do you take any medicine?")
    audio = st.audio_input("...or record your voice") if hasattr(st, "audio_input") else None
    if audio is not None:
        from asl_med import speech
        if speech.available():
            tmp = Path(tempfile.mkdtemp()) / "voice.wav"
            tmp.write_bytes(audio.getvalue())
            with st.spinner("Transcribing..."):
                text = speech.transcribe(tmp)
            st.write("Heard:", f"*{text}*")
        else:
            st.warning("Voice input needs `pip install faster-whisper`; using the typed text instead.")
    can_spell = fs.available()
    spell_on = st.checkbox("Fingerspell medical words that have no sign", value=can_spell, disabled=not can_spell,
                           help="Needs the fingerspelling library: python build_fingerspelling.py <alphabet photos folder>")
    if can_spell:
        st.caption("Fingerspelling library: ✅ built" + ("" if spell_on else " (checkbox is off: words without a sign are only listed)"))
    else:
        st.caption("Fingerspelling library: ❌ not built (run `python build_fingerspelling.py <alphabet photos folder>`, "
                   "then restart) - words without a sign are only listed, never signed.")
    c1, c2 = st.columns([1, 3])
    max_spell = c1.number_input("Max spelled words", 0, 8, 3)
    force_txt = c2.text_input("Always fingerspell these words (names, drugs), comma-separated", "",
                              help="They are spelled where they occur in the sentence, even if they would normally be skipped.")
    if st.button("Translate text → sign", type="primary"):
        lib = get_library()
        plan = llm.plan_signs(text, lib.glosses(), use_llm=use_llm, max_spell=int(max_spell),
                              force_spell=tuple(force_txt.split(",")))
        items = plan.render_items(spell=spell_on)
        st.caption("Planned by: " + (f"**LLM ({llm.last_provider()})** + validation" if plan.used_llm else "rule-based fallback"))
        st.write("Sign sequence:", plan.describe(spell=spell_on) or "(none)")
        if plan.unmappable and not spell_on:
            st.caption("No sign available for: " + ", ".join(plan.unmappable))
        if plan.notes:
            st.caption(plan.notes)
        for w in plan.warnings:
            st.caption("⚠ " + w)
        st.caption("Pronouns and function words (you, any, have...) are never spelled; questions are marked in the video instead. "
                   "Words without a sign are spelled only if the library is built and the checkbox is on.")
        if plan.negated:
            st.warning("A negation (no/not) was detected. The sign output does NOT encode it - confirm with the patient.")
        if plan.glosses or (spell_on and plan.unmappable):
            from asl_med.sign_render import render_sentence
            try:
                out, missing = render_sentence(items, Path(tempfile.mkdtemp()) / "sign.mp4", lib, mode=mode)
                st.video(str(out))
                if missing:
                    st.caption("No clip available for: " + ", ".join(missing))
            except Exception as exc:
                st.error(f"Rendering failed: {exc}")
        else:
            st.info("No medical sign found in this sentence.")

# ---------------------------------------------------------------- evaluation
with tab3:
    st.subheader("Held-out test results (10 glosses, fixed grouped split)")
    summary = EXP / "SUMMARY.json"
    if summary.exists():
        st.dataframe(pd.DataFrame(json.loads(summary.read_text())["table"]), hide_index=True)
    else:
        st.info("Run `python run_all_experiments.py` to produce the comparison table.")
    d = EXP / choice
    if (d / "calibration.json").exists():
        cal = json.loads((d / "calibration.json").read_text())
        st.caption(f"Confidence calibration (test): ECE {cal['before']['test_ece']:.3f} → {cal['after']['test_ece']:.3f} "
                   f"with temperature {cal['temperature']:.2f} fitted on the validation set.")
    if (d / "confusion_matrix.png").exists():
        st.image(str(d / "confusion_matrix.png"), caption=f"{choice}: test confusion matrix")
