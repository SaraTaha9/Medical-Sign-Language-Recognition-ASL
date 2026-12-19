"""Bidirectional ASL medical translator - demo UI.

    pip install streamlit            # once, inside the container
    streamlit run app_streamlit.py --server.address 0.0.0.0 --server.port 8501
then open http://localhost:8501 on Windows (docker-compose must publish 8501).

Microphone/camera are handled by the *browser*, so Docker does not need device access.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from asl_med import features as F
from asl_med import inference as I
from asl_med.medical_nlp import glosses_to_text, text_to_glosses
from asl_med.paths import DATASET_ROOT, LANDMARKS_MANIFEST, OUTPUT_ROOT

st.set_page_config(page_title="ASL Medical Translator", page_icon="🩺", layout="wide")
st.title("🩺 ASL Medical Translator")
st.caption("Research prototype - isolated-sign recognition on a small medical vocabulary. "
           "Not a certified medical interpreter: confirm anything critical with a human interpreter.")

EXP = OUTPUT_ROOT / "experiments"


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
    min_conf = st.slider("Minimum confidence", 0.2, 0.9, 0.5, 0.05,
                         help="Below this the system answers UNCERTAIN instead of guessing.")
    mode = st.radio("Sign rendering", ["skeleton", "video"], help="'video' replays the dataset clips (research licence).")
    st.markdown("**Recognised signs (10):** " + ", ".join(F.CORE_CLASSES))

tab1, tab2, tab3 = st.tabs(["Patient → Doctor (sign → text)", "Doctor → Patient (text / voice → sign)", "Evaluation"])

# ---------------------------------------------------------------- sign -> text
with tab1:
    src = st.radio("Video source", ["Held-out test example", "Upload a video"], horizontal=True)
    video_path: Path | None = None
    truth = None
    if src == "Upload a video":
        up = st.file_uploader("Short clip of ONE sign (mp4/mov/webm)", type=["mp4", "mov", "webm", "avi"])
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
        if st.button("Translate sign → text", type="primary"):
            with st.spinner("Extracting hand/pose landmarks and classifying..."):
                model = get_model(str(available[choice]))
                try:
                    npz = I.video_to_stabilized_npz(video_path)
                    res = I.predict_frames(F.load_frames(npz).frames, min_conf=min_conf, _model=model)
                except Exception as exc:  # show the reason instead of a stack trace
                    st.error(f"Could not process this video: {exc}")
                    st.stop()
            p = res.predictions[0]
            if p.certain:
                st.success(f"**{p.label}**  ({p.confidence:.0%})")
            else:
                st.warning("UNCERTAIN - the model is not confident enough. Ask the patient to repeat the sign.")
            st.write("Top-3:", ", ".join(f"{c} {s:.0%}" for c, s in p.top3))
            st.write("Hands tracked in", f"{res.hand_detection_ratio:.0%}", "of frames")
            st.info("To the doctor: " + (glosses_to_text(res.glosses) or "(no confident recognition)"))
            if truth:
                st.write("Ground truth:", f"**{truth}**", "✅" if truth == p.label else "❌")
    elif video_path is not None:
        st.error(f"Video not found: {video_path}")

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
    if st.button("Translate text → sign", type="primary"):
        parsed = text_to_glosses(text)
        st.write("Gloss sequence:", " → ".join(parsed.glosses) or "(none)")
        if parsed.unknown:
            st.caption("Not in the sign vocabulary (not signed): " + ", ".join(parsed.unknown))
        if parsed.negated:
            st.warning("A negation (no/not) was detected. The sign output does NOT encode it - confirm with the patient.")
        if parsed.glosses:
            from asl_med.sign_render import render_sentence
            lib = get_library()
            try:
                out, missing = render_sentence(parsed.glosses, Path(tempfile.mkdtemp()) / "sign.mp4", lib, mode=mode)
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
    rows = []
    summary = EXP / "SUMMARY.json"
    if summary.exists():
        rows = json.loads(summary.read_text())["table"]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Run `python run_all_experiments.py` to produce the comparison table.")
    d = EXP / choice
    if (d / "confusion_matrix.png").exists():
        st.image(str(d / "confusion_matrix.png"), caption=f"{choice}: test confusion matrix")
