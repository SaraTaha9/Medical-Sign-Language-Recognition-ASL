"""Speech -> text (doctor's voice). Optional dependency: ``faster-whisper``.

    pip install faster-whisper      # inside the container, once

The model (``base.en`` by default, ~140 MB) is downloaded on first use and then
runs on CPU. If it is not installed the callers fall back to typed text.
"""

from __future__ import annotations

from pathlib import Path

_MODEL = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe(audio_path: str | Path, model_size: str = "base.en", language: str = "en") -> str:
    global _MODEL
    if not available():
        raise RuntimeError("faster-whisper is not installed (pip install faster-whisper); type the text instead.")
    from faster_whisper import WhisperModel

    if _MODEL is None:
        _MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = _MODEL.transcribe(str(audio_path), language=language, beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()
