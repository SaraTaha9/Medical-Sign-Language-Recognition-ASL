"""Recording -> signs -> LLM sentence -> confidence report (shared by CLI and web app)."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from asl_med import inference as I
from asl_med import llm
from asl_med.confidence import ConfidenceReport, assess


@dataclass
class LiveResult:
    observations: list[dict]
    sentence: llm.SentenceResult
    confidence: ConfidenceReport
    hand_detection_ratio: float
    effective_signs: list[str]  # after validated LLM replacements


def interpret(res: I.SignResult, use_llm: bool = True, context: str = "") -> LiveResult:
    obs = I.to_observations(res)
    if use_llm:
        sent = llm.compose_sentence(obs, context)
    else:
        sent = llm.compose_sentence([], "")  # empty -> plain fallback below
        labels = [o["label"] for o in obs if o["label"] != "UNCERTAIN"]
        from asl_med.medical_nlp import glosses_to_text
        sent = llm.SentenceResult(sentence=glosses_to_text(labels) or "(no sign recognised with enough confidence)")
    conf = assess(obs, sent.llm_confidence, n_corrected=len(sent.corrected))
    eff = [dict(sent.corrected).get(o["label"], o["label"]) for o in obs]
    return LiveResult(obs, sent, conf, res.hand_detection_ratio, eff)


def process_recording(data: bytes | str | Path, suffix: str = ".webm", ckpt_path=I.DEFAULT_CKPT,
                      min_conf: float = 0.5, min_rest: int = 10, min_len: int = 12,
                      use_llm: bool = True, context: str = "", _model=None) -> LiveResult:
    if isinstance(data, (bytes, bytearray)):
        tmp = Path(tempfile.mkdtemp(prefix="asl_rec_")) / f"rec{suffix}"
        tmp.write_bytes(data)
    else:
        tmp = Path(data)
    res = I.predict_recording(tmp, ckpt_path=ckpt_path, min_conf=min_conf, min_rest=min_rest,
                              min_len=min_len, _model=_model)
    return interpret(res, use_llm=use_llm, context=context)
