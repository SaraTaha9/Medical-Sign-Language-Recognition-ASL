"""Transparent confidence report for a sign -> sentence result.

Three separate numbers are shown, never silently fused into a fake probability:
  recognition : how sure the sign classifier is (calibrated softmax, see calibrate_model.py)
  reasoning   : how sure the LLM says it is about the sentence (self-assessed, weaker evidence)
  level       : HIGH / MEDIUM / LOW from simple, documented rules
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConfidenceReport:
    recognition_mean: float
    recognition_min: float
    n_signs: int
    n_uncertain: int
    reasoning: float | None
    score: float          # heuristic = recognition_mean * reasoning (or recognition_mean without LLM)
    level: str            # HIGH | MEDIUM | LOW
    needs_confirmation: bool
    why: str


def assess(observations: list[dict], llm_confidence: float | None, n_corrected: int = 0) -> ConfidenceReport:
    confs = [float(o["confidence"]) for o in observations]
    n_unc = sum(1 for o in observations if o["label"] == "UNCERTAIN")
    if not confs:
        return ConfidenceReport(0.0, 0.0, 0, 0, llm_confidence, 0.0, "LOW", True, "no sign recognised")
    mean, low = float(np.mean(confs)), float(np.min(confs))
    score = mean * (llm_confidence if llm_confidence is not None else 1.0)
    reasons = []
    if n_unc:
        reasons.append(f"{n_unc} sign(s) below the confidence threshold")
    if low < 0.5:
        reasons.append(f"weakest sign only {low:.0%}")
    if llm_confidence is not None and llm_confidence < 0.6:
        reasons.append(f"LLM unsure ({llm_confidence:.0%})")
    if n_corrected:
        reasons.append(f"{n_corrected} sign(s) were changed by the LLM from the classifier's first choice")
    if n_unc or low < 0.5 or (llm_confidence is not None and llm_confidence < 0.5):
        level = "LOW"
    elif low >= 0.8 and mean >= 0.85 and (llm_confidence is None or llm_confidence >= 0.8) and not n_corrected:
        level = "HIGH"
    else:
        level = "MEDIUM"
    # in a medical setting nothing short of HIGH is acted on without confirmation (HIGH too, for diagnoses)
    return ConfidenceReport(mean, low, len(confs), n_unc, llm_confidence, float(score), level,
                            level != "HIGH", "; ".join(reasons) or "all signs recognised with high confidence")
